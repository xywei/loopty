"""The one way to make a kernel from another kernel, and what it has to say.

A transform builds the new term and says how it follows from the old one, in a
:class:`Rewrite`: where each new statement comes from, by which law its
expression may differ, and what became of each array. :func:`rewritten` checks
the record against both terms before anything is made from the new one:

1. every instance of the old kernel runs once, or its removal is justified;
2. two instances that share a cell run in the order the old ones did;
3. a read sees the write it saw before, also where its array was contracted;
4. the new term is well formed and none of its facts is refuted.

A kernel that computes something else, a gradient or a translation operator, is
:func:`derived`: only 4 can be checked, and it says what it is derived from.

What is recorded is data: the maps are affine expressions in the new loops and
the sizes, so a certificate can be written from the record alone.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, fields, replace
from typing import TYPE_CHECKING, Any

import islpy as isl
import numpy as np
import pymbolic.primitives as prim
from lanky.ir import Subscript as _lanky_Subscript
from lanky.ir import Var as _lanky_Var
from lanky.terms import init_args, structurally_equal

from loopty.ir.flow import (
    NonAffine,
    access_relation,
    expr_text,
    free_names,
    holds_over,
    statement_accesses,
)
from loopty.ir.term import Access, ArrType, Reduction, Stmt, Term
from loopty.ir.validate import validate
from loopty.schedule.dependences import _Dep, _union
from loopty.schedule.helpers import IllegalCast, _set_over
from loopty.schedule.nest import Nest, settled_nest_of

if TYPE_CHECKING:
    from loopty.schedule import Schedule
from loopty.ir.expr import (
    ADD_TYPES,
    EXPR_NODE_TYPES,
    SUBSCRIPT_TYPES,
    VAR_TYPES,
)

#: The one lane that coverage looks at, any of them.
_LANE = "_lane"

__all__ = [
    "INTEGER",
    "SAME",
    "Added",
    "Evidence",
    "Law",
    "Origin",
    "Refuted",
    "Rewrite",
    "bounded",
    "decided",
    "derived",
    "evidence_of",
    "kept",
    "kernel_of",
    "made_kernel",
    "reassociated",
    "replaced",
    "rescheduled",
    "rewritten",
    "scheduled",
]


#: The laws of an expression that is not the old one in other loops.
_ANOTHER = ("decided", "bounded")

# {{{ the record


@dataclass(frozen=True)
class Law:
    """Why a changed expression has the value of the one it replaces.

    ``same``: it is that expression, in the new loops. ``integer``: the steps of
    a sum of integers run in another order. ``reassociated``: those of the sum
    ``by`` names do, whose class allows it. ``decided``: ``by`` names what
    decided or proved that the two are equal, and carries the status of it.
    ``bounded``: they are not equal, and ``by`` says how far apart they may be.
    """

    kind: str
    by: str = ""

    def __post_init__(self) -> None:
        if self.kind not in ("same", "integer", "reassociated", *_ANOTHER):
            raise ValueError(f"{self.kind!r} is no law of a rewrite")
        if self.kind in ("reassociated", *_ANOTHER) and not self.by:
            raise ValueError(f"a {self.kind} expression has to say by what")


SAME = Law("same")
INTEGER = Law("integer")


def reassociated(by: str) -> Law:
    """The law of a sum, which ``by`` names, added up in another order."""
    return Law("reassociated", by)


def decided(by: str) -> Law:
    """The law of an equality that ``by`` decided."""
    return Law("decided", by)


def bounded(by: str) -> Law:
    """The law of a value that differs from the old one within the bound ``by``."""
    return Law("bounded", by)


@dataclass(frozen=True, eq=False)
class Origin:
    """The old instance each instance of a new statement runs, or a part of it.

    ``at`` gives the old statement's loops as affine expressions in the new
    one's loops and the sizes. A loop it leaves out has the one value the old
    domain allows. A statement may have several origins, each for the instances
    whose place is in the domain of the old statement.

    ``part`` is ``whole``, or for a sum written out as a loop ``start``, which
    stores what the sum starts from, or ``step``, which adds a term to it.
    ``over`` gives the sum's binders at a step, as ``at`` does. ``guard`` is the
    law by which the condition may differ, ``same`` or ``decided``.
    """

    stmt: str
    at: tuple[tuple[str, Any], ...]
    law: Law = SAME
    part: str = "whole"
    over: tuple[tuple[str, Any], ...] = ()
    guard: Law = SAME

    def __post_init__(self) -> None:
        if self.part not in ("whole", "start", "step"):
            raise ValueError(f"{self.part!r} is no part of a statement")

    def _key(self) -> tuple[Any, ...]:
        from loopty.ir.expr import structural_value_key

        return (
            self.stmt,
            tuple((k, structural_value_key(v)) for k, v in self.at),
            self.law,
            self.part,
            tuple((k, structural_value_key(v)) for k, v in self.over),
            self.guard,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Origin):
            return NotImplemented
        return self._key() == other._key()

    def __hash__(self) -> int:
        return hash(self._key())


@dataclass(frozen=True)
class Added:
    """A statement that stores into an array the step made, and why it is there.

    ``copy`` says that it only moves a value from one contracted array to
    another, as a shift register does, so that a read can be followed through it.
    """

    why: str
    copy: bool = False


@dataclass(frozen=True)
class Rewrite:
    """What a step says of the term it made (see the module's docstring).

    ``stmts`` has every statement of the new term. ``removed`` has the old ones
    that no longer run, each with the reason. ``arrays`` has the arrays the step
    made and why, ``dropped`` those it took
    away. An array may be in both: made again with other values. ``split`` has
    the arrays whose cells are now cells of the named ones, with the same
    subscripts. ``contracted`` has those whose cells share the cells of the
    named ones. ``lanes`` has a statement's loop over ``lane_count`` copies of
    the whole kernel, with ``lane_axis`` the axis (0 or -1) that ``widened``
    arrays got for it. ``retyped`` arrays hold their values in another sort.
    ``sizes`` has the old sizes that are expressions of the new ones, and
    ``laid`` the arrays stored in another layout: names for the old subscripts,
    and the read, in those names, that finds the value now.
    """

    step: str
    stmts: tuple[tuple[str, tuple[Origin, ...] | Added], ...]
    removed: tuple[tuple[str, str], ...] = ()
    arrays: tuple[tuple[str, str], ...] = ()
    dropped: tuple[str, ...] = ()
    split: tuple[tuple[str, tuple[str, ...]], ...] = ()
    contracted: tuple[tuple[str, tuple[str, ...]], ...] = ()
    renamed: tuple[tuple[str, tuple[str, ...]], ...] = ()
    lanes: tuple[tuple[str, str], ...] = ()
    lane_count: Any = None
    lane_axis: int = -1
    widened: tuple[str, ...] = ()
    retyped: tuple[str, ...] = ()
    sizes: tuple[tuple[str, Any], ...] = ()
    laid: tuple[tuple[str, tuple[str, ...], Any], ...] = ()


@dataclass(frozen=True)
class Evidence:
    """What a term was made from, kept on the term :func:`evidence_of` reads."""

    source: Term | None
    record: Rewrite | None
    derived_from: str = ""
    by: str = ""
    #: The decided facts of the new term. None is refuted, and one that isl left
    #: undecided says so (``fact.outcome``): a build that rests on it warns.
    facts: tuple[Any, ...] = ()

    @property
    def proved(self) -> int:
        """How many of the facts are proved."""
        from loopty.verify.decided import Outcome

        return sum(fact.outcome is Outcome.PROVED for fact in self.facts)


def evidence_of(term: Term) -> Evidence | None:
    """What :func:`rewritten` or :func:`derived` checked ``term`` against."""
    return term.__dict__.get("_rewrite_evidence")


def _unchanged(old: Stmt | None, new: Stmt) -> bool:
    """Whether a step left a statement alone, but for its place among others."""
    return old is not None and all(
        getattr(old, field.name) is getattr(new, field.name)
        for field in fields(Stmt)
        if field.name != "order"
    )


def _loops_of(source: Stmt, stmt: Stmt, renamed: Mapping[str, str]) -> tuple:
    """The loops of ``source`` among those of ``stmt``, by name, or by place."""
    if len(source.inames) == len(stmt.inames) and not any(
        renamed.get(name, name) in stmt.inames for name in source.inames
    ):
        pairs = zip(source.inames, stmt.inames, strict=True)
        return tuple((name, _lanky_Var(made)) for name, made in pairs)
    return tuple(
        (name, _lanky_Var(renamed.get(name, name)))
        for name in source.inames
        if renamed.get(name, name) in stmt.inames
    )


def kept(
    old: Term,
    new: Term,
    step: str,
    changed: Mapping[str, Origin | Added] | None = None,
    **more: Any,
) -> Rewrite:
    """The record of a step that leaves the statements it does not name alone.

    ``changed`` has the origin of each statement the step made or changed. One
    it leaves out, and that is not in the old term, stays out of the record too,
    and the record is refused.
    """
    changed = dict(changed or {})
    before = {stmt.id: stmt for stmt in old.stmts}
    stmts: list[tuple[str, tuple[Origin, ...] | Added]] = []
    for stmt in new.stmts:
        said = changed.get(stmt.id)
        if said is None and stmt.id in before:
            loops = _loops_of(before[stmt.id], stmt, {})
            said = Origin(stmt.id, loops)
        if said is not None:
            stmts.append((stmt.id, (said,) if isinstance(said, Origin) else said))
    return Rewrite(step, tuple(stmts), **more)


def replaced(
    old: Term,
    new: Term,
    step: str,
    by: str,
    *,
    remade: Collection[str] = (),
    loops: Mapping[str, str] | None = None,
) -> Rewrite:
    """The record of a step that stores the same values from other expressions.

    ``by`` names what decides that they are the same. A changed statement stores
    into the array it stored into, and may read arrays that the step made, or
    those in ``remade``, which it filled again with other values. ``loops`` has
    the new name of a loop that got one.
    """
    before = {stmt.id: stmt for stmt in old.stmts}
    had = {name for name, _typ in (*old.params, *old.temporaries)}
    has = {name for name, _typ in (*new.params, *new.temporaries)}
    made = (has - had) | set(remade)
    renamed = dict(loops or {})
    left = {
        stmt.id: _unchanged(before.get(stmt.id), stmt)
        and not any(a[0] in made for a in statement_accesses(stmt, new))
        for stmt in new.stmts
    }
    stmts: list[tuple[str, tuple[Origin, ...] | Added]] = []
    for stmt in new.stmts:
        array = stmt.assignee.array
        if array in made:
            stmts.append((stmt.id, Added(stmt.role or f"{array}, for {step}")))
            continue
        if left[stmt.id]:
            stmts.append((stmt.id, (Origin(stmt.id, _loops_of(stmt, stmt, {})),)))
            continue
        sources = [
            source
            for source in old.stmts
            if source.assignee.array == array and not left.get(source.id)
        ]
        # A statement kept its id where the step only changed its expression. The
        # others may run in the same places, under a condition isl cannot state.
        own = [
            source
            for source in sources
            if source.id == stmt.id
            and _same_field(source.guard, stmt.guard)
            and _set_over(source).is_equal(_set_over(stmt))
        ]
        stmts.append(
            (
                stmt.id,
                tuple(
                    Origin(source.id, _loops_of(source, stmt, renamed), decided(by))
                    for source in own or sources
                ),
            )
        )
    dropped = (had - has) | (set(remade) & had)
    return Rewrite(
        step,
        tuple(stmts),
        removed=tuple(
            (stmt.id, f"its array is not read after {step}")
            for stmt in old.stmts
            if stmt.assignee.array in dropped
        ),
        arrays=tuple((name, f"stored for {step}") for name in sorted(made)),
        dropped=tuple(sorted(dropped)),
    )


# }}}


# {{{ the checks


class Refuted(IllegalCast):
    """A new term with a fact that isl refutes; ``facts`` has those facts."""

    def __init__(self, step: str, facts: Sequence[Any], details: str) -> None:
        super().__init__(f"{step} failed ISL verification: {details}")
        self.fact = facts[0]
        self.facts = tuple(facts)


def _refuse(step: str, why: str) -> IllegalCast:
    return IllegalCast(f"{step} illegal: {why}")


def _undisputed(term: Term, step: str) -> tuple[Any, ...]:
    """The decided facts of ``term``, none of which may be refuted."""
    from loopty.verify.decided import Outcome, require_decided
    from loopty.verify.typing import decided_facts, refuted_text

    validate(term)
    facts = tuple(require_decided(decided_facts(term)))
    wrong = [fact for fact in facts if fact.outcome is Outcome.REFUTED]
    if wrong:
        raise Refuted(step, wrong, refuted_text(wrong))
    return facts


def _restated(term: Term, record: Rewrite) -> Term:
    """``term`` in the sizes and the layouts ``record`` says the new one has."""
    from loopty.ir.compose import _rename_type, rename_expr, rename_set
    from loopty.ir.size_conditions import SizeCondition

    if not record.sizes and not record.laid:
        return term
    sizes = dict(record.sizes)
    laid = {array: (names, read) for array, names, read in record.laid}

    def moved(expr: Any) -> Any:
        if isinstance(expr, Reduction):
            return replace(
                expr,
                body=moved(expr.body),
                clause=None if expr.clause is None else moved(expr.clause),
            )
        if isinstance(expr, tuple):
            return tuple(moved(part) for part in expr)
        if not isinstance(expr, EXPR_NODE_TYPES | Access):
            return expr
        array = _array_of(expr)
        if array in laid:
            names, read = laid[array]
            at = [moved(index) for index in _indices_of(expr)]
            return rename_expr(read, {}, dict(zip(names, at, strict=True)))
        if isinstance(expr, Access):
            return Access(expr.array, moved(expr.indices))
        args = init_args(expr)
        new = tuple(moved(arg) for arg in args)
        if all(a is b for a, b in zip(args, new, strict=True)):
            return expr
        return type(expr)(*new)

    def said(expr: Any) -> Any:
        return None if expr is None else moved(rename_expr(expr, {}, sizes))

    def stored(at: Access) -> Access:
        found = said(at)
        if _array_of(found) != at.array:
            raise _refuse(
                record.step,
                f"it stores into {at}, and one value of {at.array} is only a part of "
                "a cell in the new layout",
            )
        return Access(at.array, _indices_of(found))

    def domain(points: isl.Set | None) -> isl.Set | None:
        return None if points is None else rename_set(points, {}, sizes)

    def typed(entries: Iterable[tuple[str, Any]]) -> tuple[tuple[str, Any], ...]:
        return tuple((name, _rename_type(typ, {}, sizes)) for name, typ in entries)

    left = {name for name in term.sizes if name not in sizes}
    for value in sizes.values():
        left |= free_names(expr_text(value, None, None))
    return replace(
        term,
        params=typed(term.params),
        temporaries=typed(term.temporaries),
        sizes=tuple(sorted(left)),
        size_conditions=tuple(
            SizeCondition.of(rename_expr(need.expr, {}, sizes), need.where)
            for need in term.size_conditions
        ),
        stmts=tuple(
            replace(
                stmt,
                domain=domain(stmt.domain),
                loop_domain=domain(stmt.loop_domain),
                assignee=stored(stmt.assignee),
                expr=said(stmt.expr),
                guard=said(stmt.guard),
                path=tuple((said(cond), domain(points)) for cond, points in stmt.path),
                lets=tuple(said(value) for value in stmt.lets),
            )
            for stmt in term.stmts
        ),
    )


def _loops_map(names: Sequence[str], domain: isl.Set, at: Sequence[Any]) -> isl.Map:
    """The points of ``domain`` to the values of ``at``, all quasi-affine."""
    for expr in at:
        expr_text(expr, None, None)
    if not at:
        return isl.Map.from_domain_and_range(
            domain, isl.Set("{ [] }").align_params(domain.get_space())
        )
    return access_relation(names, domain, at)


class _Check:
    """One record, checked against the term it takes and the term it makes."""

    def __init__(
        self,
        old: Term,
        new: Term,
        record: Rewrite,
        schedule: Schedule | None,
        recipe: tuple[str, tuple, dict] | None,
    ) -> None:
        self.old = old = _restated(old, record)
        self.new = new
        self.record = record
        self.step = record.step
        self.schedule = schedule
        self.recipe = recipe or (record.step, (), {})
        self.before = {stmt.id: stmt for stmt in old.stmts}
        self.after = {stmt.id: stmt for stmt in new.stmts}
        self.said = dict(record.stmts)
        self.origins = {
            name: said
            for name, said in self.said.items()
            if not isinstance(said, Added)
        }
        self.lanes = dict(record.lanes)
        #: Where each old array went, and each new one came from.
        self.names: dict[str, tuple[str, ...]] = {
            **dict(record.split),
            **dict(record.contracted),
            **dict(record.renamed),
        }
        self.source_of = {
            name: old_name for old_name, made in self.names.items() for name in made
        }
        self.contracted = {
            name for _old, made in record.contracted for name in made
        }
        self.renamed = {
            name for _old, made in record.renamed for name in made
        }
        self.renamed_old = {old for old, _made in record.renamed}
        self.made = {name for name, _why in record.arrays}
        #: Each origin of a new statement, with the map to its instances.
        self.pieces: list[tuple[str, Origin, isl.Map]] = []
        #: The steps of each sum: the statement, its law, the sum, the loops and
        #: binders that say which term, the terms, and the old instances.
        self.added: dict[str, list[tuple[Any, ...]]] = {}
        #: The old statement that a new one is being compared with.
        self.source: Stmt = old.stmts[0]
        #: The reads of contracted arrays: the new statement and the old one, the
        #: old loops and binders in the new ones, the new loops and binders, and
        #: the two reads.
        self.moved: list[
            tuple[str, Stmt, dict[str, Any], tuple[str, ...], Any, Any]
        ] = []
        #: The reads of renamed arrays, checked by exact value flow.
        self.moved_renamed: list[
            tuple[str, Stmt, dict[str, Any], tuple[str, ...], Any, Any]
        ] = []

    def refuse(self, why: str) -> IllegalCast:
        return _refuse(self.step, why)

    def run(self) -> None:
        self.complete()
        self.arrays()
        self.statements()
        self.coverage()
        self.order()
        self.contraction()
        self.renaming()

    # the record names everything

    def complete(self) -> None:
        for name in self.after:
            if name not in self.said:
                raise self.refuse(f"its record does not say where {name} comes from")
        for name in self.said:
            if name not in self.after:
                raise self.refuse(f"its record has {name}, which it did not make")
        for name, origins in self.origins.items():
            if not origins:
                raise self.refuse(f"its record does not say where {name} comes from")
            for origin in origins:
                if origin.stmt not in self.before:
                    raise self.refuse(
                        f"{name} is said to come from {origin.stmt}, which there is not"
                    )
        removed = dict(self.record.removed)
        run = {origin.stmt for origins in self.origins.values() for origin in origins}
        own = {name for name, _typ in self.old.temporaries}
        for name, stmt in self.before.items():
            if name in run:
                if name in removed:
                    raise self.refuse(f"{name} is both removed and kept")
                continue
            if not removed.get(name):
                raise self.refuse(
                    f"{stmt.text or name} no longer runs, and its record does not "
                    "say why it may be removed"
                )
            array = stmt.assignee.array
            if array not in self.record.dropped or array not in own:
                raise self.refuse(
                    f"{stmt.text or name} is removed, and {array} is still there to "
                    "be read"
                )

    def arrays(self) -> None:
        """Every array is accounted for, and has the type it had."""

        def listed(term: Term) -> dict[str, Any]:
            return dict((*term.params, *term.temporaries, *term.tables))

        old, new = listed(self.old), listed(self.new)
        own = {name for name, _typ in self.old.temporaries}
        gone = set(self.record.dropped) | set(self.names)
        for name in old:
            if name not in new and name not in gone:
                raise self.refuse(f"its record does not say what became of {name}")
        for name in self.contracted_old - own:
            raise self.refuse(f"{name} is not the kernel's own, to be contracted")
        new_params = dict(self.new.params)
        new_temps = dict(self.new.temporaries)
        for old_name, made_names in self.record.renamed:
            if old_name not in old:
                raise self.refuse(f"{old_name} is not an array of the old kernel")
            old_typ = old[old_name]
            for made in made_names:
                if made not in new:
                    raise self.refuse(
                        f"renamed array {made} of {old_name} is missing in new kernel"
                    )
                if not _same_field(old_typ.dtype, new[made].dtype):
                    raise self.refuse(
                        f"{made} changed the element type of {old_name}"
                    )
            if old_name not in own:
                if old_name not in made_names or old_name not in new_params:
                    raise self.refuse(
                        f"caller parameter {old_name} must remain in the kernel"
                    )
                if not _same_type(old_typ, new_params[old_name]):
                    raise self.refuse(
                        f"caller parameter {old_name} changed its type"
                    )
                for made in made_names:
                    if made != old_name and made not in new_temps:
                        raise self.refuse(
                            f"renamed copy {made} of parameter {old_name} "
                            "must be a temporary"
                        )
        for name in new:
            if name in self.made or name in self.source_of:
                continue
            if name not in old or name in gone:
                raise self.refuse(f"its record does not say why there is {name}")
            if name in self.record.retyped or name in self.record.widened:
                continue
            if any(name == array for array, _names, _read in self.record.laid):
                self.relaid(name, old[name], new[name])
                continue
            if not _same_type(old[name], new[name]):
                raise self.refuse(f"{name} changed its type, which is not recorded")

    def relaid(self, name: str, old: ArrType, new: ArrType) -> None:
        """Each cell of ``old`` has one of its own in ``new``, of the same type."""
        names, read = next(
            (names, read) for array, names, read in self.record.laid if array == name
        )
        if not _same_field(old.dtype, new.dtype) or _array_of(read) != name:
            raise self.refuse(f"{name} changed its type, which is not recorded")

        def cells(typ: ArrType) -> isl.Set:
            loops = [f"_at{k}" for k in range(typ.ndim)]
            within = " and ".join(
                f"0 <= {loop} < {expr_text(axis, None, None)}"
                for loop, axis in zip(loops, typ.axes, strict=True)
            )
            sizes = ", ".join(self.new.sizes)
            return isl.Set(f"[{sizes}] -> {{ [{', '.join(loops)}] : {within} }}")

        was = cells(old)
        loops = {n: _lanky_Var(f"_at{k}") for k, n in enumerate(names)}
        at = [_substituted(index, loops) for index in _indices_of(read)]
        place = _loops_map([v.name for v in loops.values()], was, at)
        if not place.is_injective():
            raise self.refuse(f"two cells of {name} are one cell in the new layout")
        if not place.range().is_subset(cells(new)):
            raise self.refuse(f"{name} has cells that its new layout has no room for")

    @property
    def contracted_old(self) -> set[str]:
        return {name for name, _made in self.record.contracted}

    # each statement stores what the one it comes from stored

    def statements(self) -> None:
        for name, stmt in self.after.items():
            origins = self.origins.get(name)
            if origins is None:
                self.addition(stmt)
                continue
            placed = self.placed(stmt, origins)
            for origin, mapping in zip(origins, placed, strict=True):
                if len(origins) > 1 and mapping.is_empty():
                    continue  # no instance runs this one
                source = self.source = self.before[origin.stmt]
                self.pieces.append((name, origin, mapping))
                if stmt is source and origin.law == SAME:
                    continue
                env = dict(origin.at)
                if not self.same_cell(source, stmt, env):
                    raise self.refuse(
                        f"{name} stores into {stmt.assignee}, and {origin.stmt}, "
                        f"which it runs, into {source.assignee}"
                    )
                self.guarded(source, stmt, env, origin)
                self.lawful(source, stmt, env, origin, mapping)
        self.every_term()

    def addition(self, stmt: Stmt) -> None:
        said = self.said[stmt.id]
        assert isinstance(said, Added)
        if not said.why:
            raise self.refuse(f"its record does not say why it added {stmt.id}")
        if stmt.assignee.array not in self.made | self.contracted:
            raise self.refuse(
                f"it added {stmt.id}, which stores into {stmt.assignee.array}, an "
                "array it did not make"
            )
        if said.copy and not isinstance(stmt.expr, SUBSCRIPT_TYPES):
            raise self.refuse(f"{stmt.id} is no copy: it stores {stmt.expr}")

    def placed(self, stmt: Stmt, origins: Sequence[Origin]) -> list[isl.Map]:
        """The old instance of each new one, over the loops of both, by origin."""
        domain = _set_over(stmt)
        left = domain
        out: list[isl.Map] = []
        for origin in origins:
            source = self.before[origin.stmt]
            at = dict(origin.at)
            for loop in at:
                if loop not in source.inames:
                    raise self.refuse(f"{origin.stmt} has no loop {loop}")
            given = [loop for loop in source.inames if loop in at]
            try:
                here = _loops_map(stmt.inames, domain, [at[loop] for loop in given])
            except NonAffine as exc:
                raise self.refuse(f"where {stmt.id} comes from is not affine") from exc
            there = _loops_map(
                source.inames, _set_over(source), [_lanky_Var(i) for i in given]
            )
            mapping = here.apply_range(there.reverse()).coalesce()
            if not mapping.is_single_valued():
                raise self.refuse(
                    f"its record leaves open which instance of {origin.stmt} each "
                    f"instance of {stmt.id} runs"
                )
            if not mapping.domain().is_subset(left):
                raise self.refuse(f"{stmt.id} runs two statements at one instance")
            left = left.subtract(mapping.domain())
            out.append(mapping)
        if not left.is_empty():
            names = " or ".join(origin.stmt for origin in origins)
            raise self.refuse(
                f"{stmt.id} runs an instance that {names} does not have"
            )
        return out

    def same_cell(self, source: Stmt, stmt: Stmt, env: Mapping[str, Any]) -> bool:
        array = source.assignee.array
        name = stmt.assignee.array
        if name not in self.names.get(array, (array,)):
            return False
        if name in self.contracted or name in self.renamed:
            return True
        indices = self.unwidened(array, stmt.id, stmt.assignee.indices)
        if indices is None or len(indices) != len(source.assignee.indices):
            return False
        return all(
            self.same(a, b, env, stmt, stmt.inames)
            for a, b in zip(source.assignee.indices, indices, strict=True)
        )

    def unwidened(self, array: str, stmt: str, indices: Any) -> tuple | None:
        """``indices`` without the lane's, or ``None`` if that is another lane."""
        indices = tuple(indices) if isinstance(indices, tuple) else (indices,)
        if array not in self.record.widened:
            return indices
        if not indices:
            return None
        lane = indices[self.record.lane_axis]
        if not isinstance(lane, VAR_TYPES) or lane.name != self.lanes.get(stmt):
            return None
        return indices[1:] if self.record.lane_axis == 0 else indices[:-1]

    def guarded(
        self, source: Stmt, stmt: Stmt, env: Mapping[str, Any], origin: Origin
    ) -> None:
        """A statement runs where the one it comes from ran."""
        if self.same(source.guard, stmt.guard, env, stmt, stmt.inames):
            return
        if source.guard is None and self.always(stmt, stmt.guard):
            return
        # ``i % 2 == 0`` holds wherever ``i`` is ``4 * g``, and is left out there
        if stmt.guard is None and self.always(stmt, _substituted(source.guard, env)):
            return
        if origin.guard.kind == "decided" and not (
            source.guard is None or stmt.guard is None
        ):
            return
        raise self.refuse(
            f"{stmt.id} runs where {stmt.guard}, and {origin.stmt} where {source.guard}"
        )

    def always(self, stmt: Stmt, guard: Any) -> bool:
        """Whether the domain of ``stmt`` already implies ``guard``."""
        return holds_over(guard, stmt.inames, _set_over(stmt))

    def lawful(
        self,
        source: Stmt,
        stmt: Stmt,
        env: dict[str, Any],
        origin: Origin,
        mapping: isl.Map,
    ) -> None:
        """The expression differs from the old one by no more than the law allows."""
        if origin.part == "step":
            self.steps(source, stmt, env, origin, mapping)
            return
        # Another expression for the value may read the cell that it is stored in.
        if (
            stmt.kind == "accumulate"
            and source.kind != "accumulate"
            and origin.law.kind != "decided"
        ):
            raise self.refuse(f"{stmt.id} adds to a cell that {origin.stmt} stored")
        if origin.law.kind in _ANOTHER:
            if any(
                access[0] in self.contracted
                for access in statement_accesses(stmt, self.new)
                if access[2] == "read"
            ):
                raise self.refuse(
                    f"{stmt.id} reads a contracted array in another expression, "
                    "where its reads cannot be followed"
                )
            return
        old = source.expr
        if origin.part == "start":
            if source.kind == "accumulate":
                raise self.refuse(f"{origin.stmt} starts from the cell it adds to")
            old = _extracted(source, self)[2]
        elif origin.law.kind != "same":
            raise self.refuse(f"{stmt.id} is no step of a sum to be reordered")
        elif stmt.kind != source.kind:
            raise self.refuse(f"{stmt.id} stores in another way than {origin.stmt}")
        if not (
            self.same(old, stmt.expr, env, stmt, stmt.inames)
            or _same_number(old, stmt.expr)
        ):
            raise self.refuse(
                f"{stmt.id} is said to compute what {origin.stmt} does, {_text(old)}, "
                f"and it computes {_text(stmt.expr)}"
            )

    def steps(
        self,
        source: Stmt,
        stmt: Stmt,
        env: dict[str, Any],
        origin: Origin,
        mapping: isl.Map,
    ) -> None:
        """A step adds one term of the sum it comes from to the cell."""
        at = stmt.assignee
        cell = _lanky_Subscript(_lanky_Var(at.array), at.indices)
        parts = stmt.expr.children if isinstance(stmt.expr, ADD_TYPES) else ()
        if (
            stmt.kind != "accumulate"
            or len(parts) != 2
            or not _same_subscript(cell, parts[0])
        ):
            raise self.refuse(f"{stmt.id} is no step that adds to {cell}")
        from loopty.ir.trace import accesses_in

        if any(
            read.array == at.array and structurally_equal(read.indices, at.indices)
            for read in accesses_in(parts[1])
        ):
            raise self.refuse(f"{stmt.id} adds what it reads of its own sum")
        if origin.law.kind in _ANOTHER:
            return
        reduction = _extracted(source, self)[0]
        held = getattr(self.new.array_types.get(at.array), "dtype", None)
        if reduction.dtype is not None and _another_dtype(reduction.dtype, held):
            raise self.refuse(
                f"{origin.stmt} adds in {np.dtype(reduction.dtype)}, and the steps "
                f"would add in {at.array}, which is {np.dtype(held)}; store the sum "
                "in an array of the sort it adds in"
            )
        over = dict(origin.over)
        if not over or any(name not in reduction.inames for name in over):
            raise self.refuse(
                f"its record does not say which term of the sum {stmt.id} adds"
            )
        left = tuple(name for name in reduction.inames if name not in over)
        body = {**env, **over}
        if left:
            inner = parts[1]
            matches = (
                isinstance(inner, Reduction)
                and inner.op == reduction.op
                and inner.exactness == reduction.exactness
                and inner.dtype == reduction.dtype
                and len(inner.inames) == len(left)
            )
            if matches:
                body.update(
                    (name, _lanky_Var(made))
                    for name, made in zip(left, inner.inames, strict=True)
                )
                names = (*stmt.inames, *inner.inames)
                matches = self.same(
                    reduction.body, inner.body, body, stmt, names
                ) and self.same_points(reduction, inner, body, stmt, names)
        else:
            matches = self.same(reduction.body, parts[1], body, stmt, stmt.inames)
        if not matches:
            raise self.refuse(
                f"{stmt.id} adds {_text(parts[1])}, no term of {_text(reduction)}"
            )
        self.term_of(source, stmt, reduction, {**env, **over}, origin, mapping)
        self.reordered(source, stmt, reduction, over, origin, mapping)

    def term_of(
        self,
        source: Stmt,
        stmt: Stmt,
        reduction: Reduction,
        at: Mapping[str, Any],
        origin: Origin,
        mapping: isl.Map,
    ) -> None:
        """Each step is another term of the sum; :meth:`every_term` has them all."""
        names = _dims(reduction.domain)
        kept = tuple(name for name in names if name in at)
        try:
            terms = _loops_map(
                stmt.inames, _set_over(stmt), [at[name] for name in kept]
            )
        except NonAffine as exc:
            raise self.refuse(f"which term {stmt.id} adds is not affine") from exc
        if not terms.is_injective():
            raise self.refuse(f"{stmt.id} adds a term of {origin.stmt} twice")
        self.added.setdefault(source.id, []).append(
            (stmt.id, origin.law, reduction, kept, terms.range(), mapping.range())
        )

    def every_term(self) -> None:
        """The steps of a sum are its terms, each of them once."""
        for name, steps in self.added.items():
            reduction, kept = steps[0][2:4]
            names = _dims(reduction.domain)
            left = reduction.domain
            for k in reversed(range(len(names))):
                if names[k] not in kept:
                    left = left.project_out(isl.dim_type.set, k, 1)
            left = left.intersect_params(_set_over(self.before[name]).params())
            for made, _law, _red, loops, terms, _runs in steps:
                if loops != kept or not terms.is_subset(left):
                    raise self.refuse(
                        f"{made} adds what is no term of {name}, or one that was added"
                    )
                left = left.subtract(terms)
            if not self.sized(left).is_empty():
                who = " and ".join(step[0] for step in steps)
                raise self.refuse(f"the steps of {who} are not the terms of {name}")
            for one, other in itertools.combinations(steps, 2):
                if one[1] == SAME and not one[5].is_disjoint(other[5]):
                    raise self.refuse(
                        f"{one[0]} and {other[0]} add to one sum in another order"
                    )

    def reordered(
        self,
        source: Stmt,
        stmt: Stmt,
        reduction: Reduction,
        over: Mapping[str, Any],
        origin: Origin,
        mapping: isl.Map,
    ) -> None:
        """The order of the steps is one the law of the sum allows."""
        law = origin.law.kind
        if law == "integer":
            typ = self.new.array_types.get(stmt.assignee.array)
            if not _integral(getattr(typ, "dtype", None)):
                raise self.refuse(f"{origin.stmt} does not add integers")
            return
        if law == "reassociated":
            if reduction.exactness == "exact":
                raise self.refuse(f"it reassociates {origin.stmt}, an exact sum")
            return
        binders = [name for name in reduction.inames if name in over]
        if source.kind == "accumulate" or tuple(over) != tuple(
            reduction.inames[: len(over)]
        ):
            raise self.refuse(f"it adds the terms of {origin.stmt} in another order")
        nest = settled_nest_of(self.new)
        embed = nest.embed(stmt.id)
        terms = embed.reverse().apply_range(
            _loops_map(stmt.inames, _set_over(stmt), [over[name] for name in binders])
        )
        one = embed.reverse().apply_range(mapping)
        pairs = nest.before.intersect(one.apply_range(one.reverse()))
        placed = pairs.apply_domain(terms).apply_range(terms)
        lex = isl.Map.lex_lt(placed.get_space().domain())
        if not placed.is_subset(lex):
            raise self.refuse(f"it adds the terms of {origin.stmt} in another order")

    # expressions

    def same(
        self,
        old: Any,
        new: Any,
        env: Mapping[str, Any],
        stmt: Stmt,
        names: Sequence[str],
    ) -> bool:
        """Whether ``new`` is ``old`` with its loops read from ``env``."""
        if isinstance(old, VAR_TYPES):
            if old.name in env:
                return _equal_index(env[old.name], new)
            if isinstance(new, VAR_TYPES) and new.name == old.name:
                return old.name not in self.names and old.name not in self.made
            return (
                isinstance(new, VAR_TYPES)
                and new.name in self.names.get(old.name, ())
                and new.name not in self.contracted
            )
        if isinstance(old, Reduction):
            if (
                not isinstance(new, Reduction)
                or (old.op, old.exactness) != (new.op, new.exactness)
                or old.dtype is not new.dtype and old.dtype != new.dtype
                or len(old.inames) != len(new.inames)
            ):
                return False
            inside = {
                **env,
                **{
                    a: _lanky_Var(b)
                    for a, b in zip(old.inames, new.inames, strict=True)
                },
            }
            names = (*names, *new.inames)
            return self.same_points(
                old, new, inside, stmt, names
            ) and self.same(old.body, new.body, inside, stmt, names)
        array = _array_of(old)
        if array is not None:
            made = _array_of(new)
            if made is None or made not in self.names.get(array, (array,)):
                return False
            if array not in self.names and made in self.made:
                return False
            before, after = _indices_of(old), _indices_of(new)
            if made in self.contracted:
                self.moved.append(
                    (stmt.id, self.source, dict(env), tuple(names), old, new)
                )
                return True
            if made in self.renamed:
                self.moved_renamed.append(
                    (stmt.id, self.source, dict(env), tuple(names), old, new)
                )
                return True
            cut = self.unwidened(array, stmt.id, after)
            return (
                cut is not None
                and len(cut) == len(before)
                and all(
                    self.same(a, b, env, stmt, names)
                    for a, b in zip(before, cut, strict=True)
                )
            )
        if isinstance(old, tuple):
            return (
                isinstance(new, tuple)
                and len(old) == len(new)
                and all(
                    self.same(a, b, env, stmt, names)
                    for a, b in zip(old, new, strict=True)
                )
            )
        if isinstance(old, EXPR_NODE_TYPES):
            from loopty.ir.expr import node_kind

            if (
                isinstance(new, EXPR_NODE_TYPES)
                and node_kind(old) == node_kind(new)
                and self.same(_parts(old), _parts(new), env, stmt, names)
            ):
                return True
            return _is_index(old, env) and _equal_index(_substituted(old, env), new)
        return type(old) is type(new) and bool(old == new) or _both_nan(old, new)

    def same_points(
        self,
        old: Reduction,
        new: Reduction,
        env: Mapping[str, Any],
        stmt: Stmt,
        names: Sequence[str],
    ) -> bool:
        """Whether two sums have the same terms, one read in the other's loops."""
        # What a sum around it binds is a parameter of a domain, and it is a loop of
        # the domain where that sum is written out.
        was = _with_loops(
            old.domain,
            [name for name in _params(old.domain) if name in env],
        )
        seen = [env[name] for name in _dims(was)[len(_dims(old.domain)):]]
        now = _with_loops(new.domain, [
            *(name for name in _params(new.domain) if name in names),
            *(at.name for at in seen if isinstance(at, VAR_TYPES)),
        ])
        dims, made = _dims(was), _dims(now)
        if old.domain is new.domain and all(
            isinstance(env.get(name), VAR_TYPES) and env[name].name == name
            for name in dims
        ):
            return True
        if any(name not in env for name in dims) or set(made) - set(names):
            return False
        everywhere = isl.Set.universe(now.get_space())
        try:
            back = _loops_map(made, everywhere, [env[name] for name in dims])
        except NonAffine:
            return False
        old_points = was.apply(back.reverse())
        # Only the instances that run matter, and a domain need not repeat them.
        running = _loops_map(
            made,
            everywhere,
            [_lanky_Var(name) for name in stmt.inames if name in made],
        )
        keep = [name in made for name in stmt.inames]
        domain = _set_over(stmt)
        for k in reversed(range(len(keep))):
            if not keep[k]:
                domain = domain.project_out(isl.dim_type.set, k, 1)
        running = running.intersect_range(domain).domain()
        return bool(
            old_points.intersect(running).is_equal(now.intersect(running))
        )

    # check 1

    def coverage(self) -> None:
        """Each old instance runs once, for each array it stores into now."""
        split = dict(self.record.split)
        for name, source in self.before.items():
            mine = [piece for piece in self.pieces if piece[1].stmt == name]
            if not mine:
                if name not in dict(self.record.removed) and not self.sized(
                    _set_over(source)
                ).is_empty():
                    raise self.refuse(f"instances of {source.text or name} do not run")
                continue
            stored = {self.after[made].assignee.array for made, _o, _m in mine}
            missing = set(split.get(source.assignee.array, ())) - stored
            if missing:
                raise self.refuse(
                    f"nothing stores what {name} did into {', '.join(sorted(missing))}"
                )
            whole = [
                (made, mapping)
                for made, origin, mapping in mine
                if origin.part != "step"
            ]
            if not whole:
                if source.kind != "accumulate":
                    raise self.refuse(
                        f"it adds the terms of {name} to a cell that nothing starts"
                    )
                continue
            every = self.in_all_lanes(self.sized(_set_over(source)))
            done: dict[str, list[isl.Set]] = {array: [] for array in stored}
            for made, mapping in whole:
                array = self.after[made].assignee.array
                mapping = self.in_one_lane(made, mapping)
                if not mapping.is_injective():
                    raise self.refuse(f"{made} runs an instance of {name} twice")
                runs = self.sized(mapping.range())
                if not all(runs.is_disjoint(others) for others in done[array]):
                    raise self.refuse(f"{made} runs instances of {name} again")
                done[array].append(runs)
            # Many strips are quick to join, and slow to take away one by one.
            if not all(_covers(parts, every) for parts in done.values()):
                raise self.refuse(f"instances of {source.text or name} do not run")

    def sized(self, points: isl.Set) -> isl.Set:
        """``points`` for the sizes the new kernel takes, none of them negative.

        A call with sizes that break a condition of it is refused, so there is
        nothing it has to run for them.
        """
        needs = self.new.size_conditions
        names = {*self.old.sizes, *self.new.sizes}
        if not names:
            return points
        said = [f"{name} >= 0" for name in sorted(names)]
        said += [f"({need.constraint()})" for need in needs]
        names.update(name for need in needs for name in need.names)
        sizes = ", ".join(sorted(names))
        context = isl.Set(f"[{sizes}] -> {{ : {' and '.join(said)} }}")
        return points.intersect_params(context.params())

    def in_one_lane(self, made: str, mapping: isl.Map) -> isl.Map:
        """``mapping`` where the lane's loop has one value, any of them."""
        lane = self.lanes.get(made)
        if lane is None:
            return mapping
        last = mapping.dim(isl.dim_type.param)
        mapping = mapping.add_dims(isl.dim_type.param, 1).set_dim_name(
            isl.dim_type.param, last, _LANE
        )
        at = self.after[made].inames.index(lane)
        return mapping.equate(isl.dim_type.in_, at, isl.dim_type.param, last)

    def in_all_lanes(self, points: isl.Set) -> isl.Set:
        """``points`` where the lane is one of those the record counts."""
        if not self.lanes:
            return points
        count = self.record.lane_count
        try:
            text = expr_text(count, None, None)
        except (NonAffine, ValueError, TypeError) as exc:
            raise self.refuse(f"it has {count} lanes, which is not affine") from exc
        names = ", ".join(sorted({_LANE, *free_names(text)}))
        lanes = isl.Set(f"[{names}] -> {{ : 0 <= {_LANE} < {text} }}")
        return points.intersect_params(lanes.params())

    # check 2, and 3 for the arrays that keep their cells

    def order(self) -> None:
        if len(self.old.stmts) == len(self.new.stmts) and all(
            a is b for a, b in zip(self.old.stmts, self.new.stmts, strict=True)
        ):
            return
        old, new = settled_nest_of(self.old), settled_nest_of(self.new)
        self.filled(old, new)
        aside = self.made | self.contracted
        deps = [dep for dep in new.deps if dep.array not in aside]
        extra = new.unnamed
        acts = self.acts_for(old, new)
        mine = [(dep, dep.relation) for dep in deps]
        relations = [relation for _dep, relation in mine]
        if extra is not None:
            relations.append(extra)
        total = _union(relations)
        if total is None:
            return
        same = isl.Map.identity(old.instances.get_space().map_from_set())
        allowed = old.before.union(same)
        lanes = self.lane_pairs(new)
        if lanes is not None and not total.is_subset(lanes):
            raise self.refuse("two of its lanes share a cell that one of them stores")

        def backwards(relation: isl.Map) -> isl.Map:
            pairs = relation.apply_domain(acts).apply_range(acts)
            return pairs.subtract(allowed).reverse().coalesce()

        wrong = backwards(total)
        if not wrong.is_empty():
            self.reordered_pairs(old, mine, wrong, backwards)
        self.one_instance(deps, acts, old)
        self.inlined(old, mine, extra, acts)

    def filled(self, old: Nest, new: Nest) -> None:
        """No array the step made is read before it is stored."""
        for stmt in self.new.stmts:
            for access in statement_accesses(stmt, self.new):
                if access[0] not in self.made or access[2] == "write":
                    continue
                late = new.unfilled(stmt, access)
                if late is None:
                    continue
                # Say why it could not be stored earlier, if that is it.
                acts = self.runs(old, new)
                through = _union(
                    dep.relation
                    for dep in new.deps
                    if dep.kind == "raw" and dep.array not in self.made
                )
                if through is not None:
                    pairs = (
                        through.apply_range(late.reverse())
                        .apply_domain(acts)
                        .apply_range(acts)
                    )
                    self.name_pair(
                        (dep, dep.relation.intersect(pairs)) for dep in old.deps
                    )
                raise self.refuse(f"{stmt.id} reads {access[0]} before it is stored")

    def acts_for(self, old: Nest, new: Nest) -> isl.Map:
        """Each new instance to the old ones it runs, or stores something for."""
        acts = self.runs(old, new)
        stored = {stmt.assignee.array for stmt in self.new.stmts} - self.made
        helpers = {
            name
            for name, said in self.said.items()
            if isinstance(said, Added)
            and self.after[name].assignee.array in self.made
        }
        if not any(
            access[0] in stored
            for name in helpers
            for access in statement_accesses(self.after[name], self.new)
        ):
            return acts
        # A statement that was added stores for whoever reads it, at first hand
        # or through others that were added.
        flow = _union(
            source
            for stmt in self.new.stmts
            for access in statement_accesses(stmt, self.new)
            if access[0] in self.made and access[2] != "write"
            for source in (new.flow(stmt, access),)
            if source is not None
        )
        if flow is None:
            return acts
        for _ in helpers:
            more = flow.reverse().apply_range(acts)
            if more.is_subset(acts):
                break
            acts = acts.union(more).coalesce()
        return acts

    def runs(self, old: Nest, new: Nest) -> isl.Map:
        """Each instance with an origin to the old instance it runs."""
        found = _union(
            new.embed(name)
            .reverse()
            .apply_range(mapping)
            .apply_range(old.embed(origin.stmt))
            for name, origin, mapping in self.pieces
        )
        assert found is not None  # a kernel runs something of the one before it
        return found

    def lane_pairs(self, new: Nest) -> isl.Map | None:
        if not self.lanes:
            return None
        lane = _union(
            new.embed(name)
            .reverse()
            .apply_range(
                _loops_map(
                    self.after[name].inames,
                    _set_over(self.after[name]),
                    [_lanky_Var(loop)],
                )
            )
            for name, loop in self.lanes.items()
        )
        assert lane is not None
        return lane.apply_range(lane.reverse())

    def one_instance(self, deps: Sequence[_Dep], acts: isl.Map, old: Nest) -> None:
        """What was one instance reads before it writes, and writes a cell once."""
        shared = acts.apply_range(acts.reverse())
        for dep in deps:
            if dep.kind == "war":
                continue
            sink = self.after[dep.sink]
            # A step reads the sum so far, and stores the next one.
            if (
                dep.array == sink.assignee.array
                and any(o.part == "step" for o in self.origins.get(sink.id, ()))
                and structurally_equal(dep.sink_indices, sink.assignee.indices)
            ):
                continue
            if dep.relation.is_disjoint(shared):
                continue
            if dep.kind == "raw":
                again = dep.relation.intersect(shared)
                self.partial_sum(old, again.apply_domain(acts).apply_range(acts))
            how = (
                f"{dep.sink} stores into it again"
                if dep.kind == "waw"
                else f"{dep.sink} reads the new value"
            )
            raise self.refuse(
                f"{dep.source} stores into {dep.array} for an instance that is not "
                f"done with it: {how}"
            )

    def partial_sum(self, old: Nest, again: isl.Map) -> None:
        """Refuse a sum that reads the cell its steps now store into."""
        for inner in old.within:
            pairs = inner.relation.intersect(again)
            if pairs.is_empty():
                continue
            plan = self.plan()
            witness = plan._pair_in(pairs.wrap().lexmin().unwrap())
            first, _second = plan._named(*witness[:2])
            cell, at, _note = plan._cell_and_sizes(
                inner, witness[0][1], witness[2], None
            )
            message = (
                f"{self.step} illegal: {first} reads {cell} in its sum and stores "
                f"the sum there, and the steps store the partial sums{at}"
            )
            raise IllegalCast(
                message,
                witness=witness,
                fact=plan._order_fact(self.step, self.recipe, message, witness),
                instances=plan._witnessed(witness),
            )

    def inlined(
        self,
        old: Nest,
        mine: Sequence[tuple[_Dep, isl.Map]],
        extra: isl.Map | None,
        acts: isl.Map,
    ) -> None:
        """What a removed statement read is read where it is still the same."""
        removed = {name for name, _why in self.record.removed}
        gone = set(self.record.dropped)
        turned = [
            dep
            for dep in old.deps
            if dep.array not in gone and (dep.source in removed or dep.sink in removed)
        ]
        shared = {dep.array for dep in turned}
        total = _union(
            [
                relation
                for dep, relation in mine
                if self.source_of.get(dep.array, dep.array) in shared
            ]
            + ([] if extra is None else [extra])
        )
        if not turned or total is None:
            return
        flow = _union(
            source
            for stmt in self.old.stmts
            for access in statement_accesses(stmt, self.old)
            if access[0] in gone and access[2] != "write"
            for source in (old.flow(stmt, access),)
            if source is not None
        )
        if flow is None:
            return
        every = acts
        through = acts
        for _ in range(len(removed) + 1):
            through = through.apply_range(flow).coalesce()
            if through.is_empty():
                break
            every = every.union(through)
        pairs = total.apply_domain(every).apply_range(every).reverse()

        def moved() -> Iterator[tuple[_Dep, isl.Map]]:
            for dep in turned:
                yield dep, dep.relation.intersect(pairs)

        self.name_pair(moved())

    # check 3 for contracted arrays

    def contraction(self) -> None:
        if not self.record.contracted:
            return
        old, new = settled_nest_of(self.old), settled_nest_of(self.new)
        copies = _union(
            source
            for stmt in self.new.stmts
            if isinstance(self.said[stmt.id], Added) and self.said[stmt.id].copy
            for access in statement_accesses(stmt, self.new)
            if access[0] in self.contracted and access[2] == "read"
            for source in (new.flow(stmt, access),)
            if source is not None
        )
        acts = self.runs(old, new)
        for name, origin, _mapping in self.pieces:
            source = self.before[origin.stmt]
            if (
                source.assignee.array in self.contracted_old
                and source.kind == "accumulate"
            ):
                self.moved.append(self.own_read(self.after[name], source, origin))
        for name, source, env, names, before, after in self.moved:
            was = self.found(old, source, before)
            if was is None:
                continue  # no statement had stored a value to be read
            then, _domain, loops = was
            reading = self.found(new, self.after[name], after, names)
            if reading is None:
                raise self.refuse(f"no statement stores what {name} reads, {after}")
            now, domain, _loops = reading
            if copies is not None:
                for _ in self.new.stmts:
                    through = now.apply_range(copies)
                    if through.is_empty():
                        break
                    stored = now.range().subtract(copies.domain())
                    now = now.intersect_range(stored).union(through)
            # b[0] is b[p] only where p is 0, and never b[p + 1]: no size is negative
            place = _loops_map(names, self.sized(domain), [env[loop] for loop in loops])
            if not place.apply_range(then).is_subset(now.apply_range(acts)):
                raise self.refuse(
                    f"{name} reads {after}, where another value has replaced the one "
                    f"that {source.id} read from {before}"
                )

    def renaming(self) -> None:
        """Check that renamed arrays preserve every read's value and final outputs."""
        if not self.record.renamed:
            return
        old, new = settled_nest_of(self.old), settled_nest_of(self.new)
        acts = self.runs(old, new)
        moved = list(self.moved_renamed)
        for name, origin, _mapping in self.pieces:
            source = self.before[origin.stmt]
            if (
                source.assignee.array in self.renamed_old
                and source.kind == "accumulate"
            ):
                moved.append(self.own_read(self.after[name], source, origin))
        for name, source, env, names, before, after in moved:
            old_arr = _array_of(before)
            new_arr = _array_of(after)
            was = self.found(old, source, before)
            reading = self.found(new, self.after[name], after, names)
            if was is None:
                if new_arr != old_arr:
                    raise self.refuse(
                        f"{name} reads {after}, which has no store in the new kernel "
                        f"(original {source.id} read initial {before})"
                    )
                if reading is not None:
                    raise self.refuse(
                        f"{name} reads {after} after a store, where {source.id} read "
                        f"initial {before}"
                    )
                continue
            then, old_domain, loops = was
            if reading is None:
                raise self.refuse(f"no statement stores what {name} reads, {after}")
            now, new_domain, _loops = reading
            place = _loops_map(
                names, self.sized(new_domain), [env[loop] for loop in loops]
            )
            if not place.apply_range(then).is_subset(now.apply_range(acts)):
                raise self.refuse(
                    f"{name} reads {after}, which sees a different store than "
                    f"{source.id} read from {before}"
                )
            # Any point that read initial caller memory in `old` must still read
            # initial memory on the original parameter in `new`.
            unwritten = old_domain.subtract(then.domain())
            if not unwritten.is_empty():
                if new_arr != old_arr:
                    raise self.refuse(
                        f"{name} reads {after}, missing initial values of {before}"
                    )
                new_unwritten = new_domain.subtract(now.domain())
                if not place.intersect_range(unwritten).domain().is_subset(
                    new_unwritten
                ):
                    raise self.refuse(
                        f"{name} reads {after} after an extra store on points that "
                        f"read initial {before}"
                    )

        # Caller-visible parameters must keep their exact final values at every cell.
        own = {n for n, _ in self.old.temporaries} - {self.old.result}
        for old_name in self.renamed_old - own:
            old_stores = old.stores(old_name)
            if old_stores is None or old_stores.is_empty():
                continue
            if not all(
                old._told(s.assignee.indices)
                for s in self.old.stmts
                if s.assignee.array == old_name and s.kind != "evaluate"
            ):
                raise self.refuse(
                    f"cannot verify final values of caller parameter {old_name} "
                    "(non-affine subscripts)"
                )
            new_stores = new.stores(old_name)
            if new_stores is None or new_stores.is_empty():
                raise self.refuse(
                    f"caller parameter {old_name} lost its final stores after rename"
                )
            last_old = (
                old_stores.reverse()
                .apply_range(old.time)
                .lexmax()
                .apply_range(old.time.reverse())
                .intersect_range(old.instances)
                .coalesce()
            )
            last_new = (
                new_stores.reverse()
                .apply_range(new.time)
                .lexmax()
                .apply_range(new.time.reverse())
                .intersect_range(new.instances)
                .coalesce()
            )
            mapped_new = last_new.apply_range(acts).coalesce()
            if not mapped_new.is_equal(last_old):
                raise self.refuse(
                    f"caller parameter {old_name} does not keep its final values "
                    "after rename"
                )

    @staticmethod
    def own_read(stmt: Stmt, source: Stmt, origin: Origin) -> tuple:
        """The read of the cell an update adds to, as :attr:`moved` has it."""
        return (
            stmt.id,
            source,
            dict(origin.at),
            tuple(stmt.inames),
            source.assignee,
            stmt.assignee,
        )

    @staticmethod
    def found(
        nest: Nest, stmt: Stmt, read: Any, names: Sequence[str] | None = None
    ) -> tuple[isl.Map, isl.Set, tuple[str, ...]] | None:
        """What stored each value ``read`` has, over the loops it is made in."""
        for access in statement_accesses(stmt, nest.term):
            array, indices, kind, inames, domain = access
            if (
                array == _array_of(read)
                and kind != "write"
                and structurally_equal(tuple(indices), _indices_of(read))
                and (names is None or tuple(names) == tuple(inames))
            ):
                source = nest.sources(stmt, access)
                return None if source is None else (source, domain, tuple(inames))
        return None

    # what a refusal names

    def plan(self) -> Schedule:
        """A schedule of the old term, which names its instances in a refusal."""
        if self.schedule is None:
            from loopty.schedule import Schedule as ScheduleCls
            from loopty.schedule.batch_lift import TermKernel

            self.schedule = ScheduleCls(TermKernel(self.old), target="c")
        return self.schedule

    def reordered_pairs(
        self,
        old: Nest,
        mine: Sequence[tuple[_Dep, isl.Map]],
        wrong: isl.Map,
        backwards: Callable[[isl.Map], isl.Map],
    ) -> None:
        """Refuse the pairs of ``wrong``, which the new order turned around."""

        def turned() -> Iterator[tuple[_Dep, isl.Map]]:
            for dep, relation in mine:
                pairs = backwards(relation)
                if pairs.is_empty():
                    continue
                array = self.source_of.get(dep.array, dep.array)
                for was in old.deps:
                    if was.array == array:
                        yield was, was.relation.intersect(pairs)

        self.name_pair(turned())
        plan = self.plan()
        witness = plan._pair_in(wrong)
        first, second = plan._named(*witness[:2])
        message = f"{self.step} illegal: it runs {second} before {first}"
        raise IllegalCast(
            message,
            witness=witness,
            fact=plan._order_fact(self.step, self.recipe, message, witness),
            instances=plan._witnessed(witness),
        )

    def name_pair(self, pairs: Iterable[tuple[_Dep, isl.Map]]) -> None:
        """Refuse the first of ``pairs`` there is, by the cell the two share."""

        def named() -> Iterator[tuple[_Dep, isl.Map, str]]:
            for dep, relation in pairs:
                same = isl.Map.identity(relation.get_space().domain().map_from_set())
                relation = relation.subtract(same)
                if not relation.is_empty():
                    earliest = relation.wrap().lexmin().unwrap()
                    yield dep, earliest, f"{dep.kind} on {dep.array}"

        found = named()
        first = next(found, None)
        if first is None:
            return
        plan = self.plan()
        bad = plan._first_named(itertools.chain((first,), found))
        assert bad is not None
        message = plan._render_violation(self.step, *bad, step=self.recipe[0])
        raise IllegalCast(
            message,
            witness=bad[1],
            fact=plan._order_fact(self.step, self.recipe, message, bad[1]),
            instances=plan._witnessed(bad[1]),
        )


def _covers(parts: Sequence[isl.Set], every: isl.Set) -> bool:
    """Whether ``parts`` together have every point of ``every``."""
    if not parts:
        return bool(every.is_empty())
    whole = parts[0]
    for part in parts[1:]:
        whole = whole.union(part)
    return bool(every.is_subset(whole.coalesce()))


def _extracted(stmt: Stmt, check: _Check) -> tuple[Any, bool, Any]:
    """The sum a statement stores, and what it starts from."""
    from loopty.ir.term import _extract_top_sum

    try:
        return _extract_top_sum(stmt)
    except ValueError as exc:
        raise check.refuse(f"{stmt.id} stores no sum to take steps of") from exc


def _text(expr: Any) -> str:
    """``expr`` in a message, also where a sum in it has no text of its own."""
    try:
        return str(expr)
    except ValueError:
        return repr(expr)


def _params(domain: isl.Set) -> tuple[str, ...]:
    return tuple(domain.get_var_names(isl.dim_type.param))


def _with_loops(domain: isl.Set, names: Sequence[str]) -> isl.Set:
    """``domain`` with the parameters ``names`` as loops of it, at the end."""
    kind = isl.dim_type.set
    for name in names:
        if name in _dims(domain):
            continue
        count, at = domain.dim(kind), domain.find_dim_by_name(isl.dim_type.param, name)
        if at < 0:
            domain = domain.add_dims(kind, 1).set_dim_name(kind, count, name)
        else:
            domain = domain.move_dims(kind, count, isl.dim_type.param, at, 1)
    return domain


def _dims(domain: isl.Set) -> tuple[str, ...]:
    return tuple(domain.get_var_names(isl.dim_type.set))


def _array_of(expr: Any) -> str | None:
    from loopty.ir.term import Access

    if isinstance(expr, Access):
        return expr.array
    if isinstance(expr, SUBSCRIPT_TYPES) and isinstance(expr.aggregate, VAR_TYPES):
        return expr.aggregate.name
    return None


def _indices_of(expr: Any) -> tuple[Any, ...]:
    if isinstance(expr, SUBSCRIPT_TYPES):
        return expr.index if isinstance(expr.index, tuple) else (expr.index,)
    return tuple(expr.indices)


def _same_subscript(left: Any, right: Any) -> bool:
    return (
        _array_of(right) is not None
        and _array_of(left) == _array_of(right)
        and structurally_equal(_indices_of(left), _indices_of(right))
    )


def _parts(node: Any) -> tuple[Any, ...]:
    import sys

    if sys.modules.get("loopy") is not None:
        from loopy.symbolic import TypeCast

        if isinstance(node, TypeCast):
            return (str(node.type), node.child)
    return init_args(node)


def _is_index(expr: Any, env: Mapping[str, Any]) -> bool:
    """Whether ``expr`` is arithmetic of loops and sizes, equal where isl says so."""
    try:
        expr_text(_substituted(expr, env), None, None)
    except (NonAffine, ValueError, TypeError):
        return False
    return True


def _substituted(expr: Any, env: Mapping[str, Any]) -> Any:
    from loopty.ir.compose import rename_expr

    return rename_expr(expr, {}, dict(env))


def _equal_index(left: Any, right: Any) -> bool:
    """Whether two quasi-affine expressions are equal everywhere."""
    if structurally_equal(left, right):
        return True
    try:
        texts = [expr_text(expr, None, None) for expr in (left, right)]
        names = sorted(free_names(" ".join(texts)))
        differ = isl.Set(
            f"[{', '.join(names)}] -> {{ : not ({texts[0]} = {texts[1]}) }}"
        )
    except (NonAffine, ValueError, TypeError, isl.Error):
        return False
    return bool(differ.is_empty())


def _both_nan(left: Any, right: Any) -> bool:
    try:
        return type(left) is type(right) and bool(np.isnan(left) and np.isnan(right))
    except TypeError:
        return False


def _same_number(left: Any, right: Any) -> bool:
    """Whether two constants, ``0`` and ``0.0`` say, are one value in a cell."""
    return prim.is_constant(left) and prim.is_constant(right) and bool(left == right)


def _integral(sort: Any) -> bool:
    from loopty.ir.contract import integral_sort

    if sort is None:
        return False
    try:
        return np.dtype(sort).kind in "iu"
    except TypeError:
        return bool(integral_sort(sort))


def _another_dtype(left: Any, right: Any) -> bool:
    """Whether two sorts are both numpy's, and not the same one."""
    if left is None or right is None:
        return False
    try:
        return np.dtype(left) != np.dtype(right)
    except TypeError:
        return False


def _same_type(old: Any, new: Any) -> bool:
    if old is new:
        return True
    if isinstance(old, ArrType) and isinstance(new, ArrType):
        return all(
            _same_field(getattr(old, field.name), getattr(new, field.name))
            for field in fields(ArrType)
        )
    return _same_field(old, new)


def _same_field(old: Any, new: Any) -> bool:
    if old is new:
        return True
    if isinstance(old, isl.Set) and isinstance(new, isl.Set):
        return bool(old.is_equal(new))
    if isinstance(old, np.ndarray) or isinstance(new, np.ndarray):
        return bool(np.array_equal(old, new))
    try:
        return structurally_equal(old, new)
    except Exception:  # noqa: BLE001 - two sorts that cannot be compared differ
        return False


# }}}


# {{{ the constructors


def _stamped(term: Term, evidence: Evidence) -> Term:
    term.__dict__["_rewrite_evidence"] = evidence
    return term


def rewritten(
    old: Term,
    new: Term,
    record: Rewrite | None,
    *,
    schedule: Schedule | None = None,
    recipe: tuple[str, tuple, dict] | None = None,
) -> Term:
    """``new``, made from ``old`` as ``record`` says, or a refusal.

    ``schedule`` and ``recipe``, the step as the schedule keeps it, are only
    for the words of a refusal.
    """
    if not isinstance(record, Rewrite):
        raise IllegalCast(
            f"{new.name} was made from {old.name} without a record of how; a step "
            "says where its statements come from (loopty.schedule.rewrites)"
        )
    _Check(old, new, record, schedule, recipe).run()
    facts = _undisputed(new, record.step)
    return _stamped(new, Evidence(old, record, facts=facts))


def derived(new: Term, source: Any, by: str) -> Term:
    """``new``, a kernel that computes something else than ``source``.

    ``source`` is the kernel or term it is derived from, or words for something
    that is no kernel, and ``by`` names what says how the two are related. Only
    the new term itself is checked.
    """
    if source is None or not by:
        raise IllegalCast(
            f"{new.name} has to say what it is derived from, and by what"
        )
    facts = _undisputed(new, by)
    old = source if isinstance(source, Term) else getattr(source, "term", None)
    name = getattr(source, "name", None) or getattr(source, "__name__", source)
    return _stamped(
        new,
        Evidence(old if isinstance(old, Term) else None, None, str(name), by, facts),
    )


def _checked(term: Term) -> Term:
    if evidence_of(term) is None:
        raise IllegalCast(
            f"{term.name} was made without a record; make it with rewritten() or "
            "derived() (loopty.schedule.rewrites)"
        )
    return term


def made_kernel(
    term: Term,
    origin: Any,
    suffix: str = "",
    **more: Any,
) -> Any:
    """The kernel of a term that :func:`rewritten` or :func:`derived` returned.

    The term ``origin`` itself has is a kernel already, and needs no record.
    """
    from loopty.schedule.batch_lift import TermKernel

    name = getattr(origin, "qualname", getattr(origin, "__name__", term.name))
    said: dict[str, Any] = {
        "origin": origin,
        "qualname": f"{name}.{suffix}" if suffix else name,
        "where": getattr(origin, "where", term.where),
        "module": getattr(origin, "module", ""),
        **more,
    }
    own = getattr(origin, "term", None) is term
    return TermKernel(term if own else _checked(term), **said)


def kernel_of(cls: Any, term: Term, **more: Any) -> Any:
    """A kernel of the class ``cls`` with a term that was checked."""
    return cls(_checked(term), **more)


def scheduled(schedule: Schedule, kernel: Any) -> Schedule:
    """A schedule of ``kernel``, made from the kernel ``schedule`` is for."""
    from loopty.schedule import Schedule as ScheduleCls

    _checked(kernel.term)
    out = ScheduleCls(
        kernel,
        target=schedule.__dict__.get("_raw_target", schedule._target),
        sizes=dict(schedule._sizes),
        _layouts=dict(schedule._layouts),
        _parent_source=schedule._source,
    )
    out._split_complex_meta = schedule._split_complex_meta
    out._storage_metas = schedule._storage_metas
    return out


def rescheduled(
    schedule: Schedule,
    term: Term,
    text: str,
    recipe: tuple[str, tuple, dict],
    *,
    names_from: Any = None,
    target: str | None = None,
) -> Schedule:
    """``schedule`` built again on ``term``, with the step ``text`` taken."""
    from loopty.schedule.helpers import _called_at

    _checked(term)
    state = schedule.__dict__
    out = type(schedule)(
        schedule._source,
        target=state.get("_raw_target", schedule._target) if target is None else target,
        sizes=dict(schedule._sizes),
        _layouts=dict(schedule._layouts),
        _term=term,
        _names_from=state.get("_names_from") if names_from is None else names_from,
    )
    out._first_source = schedule._first_source
    out._source_steps = schedule._source_steps
    out._traced = schedule.traced
    out._made_at = schedule._made_at
    out._examples = schedule._examples
    out._history = (*schedule._history, text)
    out._steps = (*schedule._steps, recipe)
    out._steps_at = (*schedule._steps_at, _called_at())
    out._term_steps = len(out._steps)
    out._reassoc = frozenset(schedule._reassoc)
    out._facts = tuple(schedule._facts)
    out._split_complex_meta = schedule._split_complex_meta
    out._storage_metas = schedule._storage_metas
    for name in ("_rewrites", "_precomputes", "_tabulates", "_implementations"):
        out.__dict__[name] = state.get(name, ())
    for name in ("_blocks", "_walk", "_made_by", "_expanded_aliases"):
        if name in state:
            out.__dict__[name] = state[name]
    for binder, loop in state.get("_expanded_aliases", ()):
        if loop in out._order:
            out._loops.setdefault((binder, None, ()), (loop,))
    return out


def _ensure_loopy_base(schedule: Schedule, skip: int) -> Schedule:
    """Build the eager-``loopy`` base schedule for :meth:`Schedule._ensure_loopy`."""
    return type(schedule)(
        schedule._source if skip else schedule._first_source,
        target=schedule._raw_target,
        sizes=dict(schedule._sizes),
        _layouts=dict(schedule._layouts) or None,
        _term=(
            schedule._term
            if skip
            else (None if schedule._term is schedule._traced else schedule._term)
        ),
        _names_from=getattr(schedule, "_names_from", None),
        _parent_source=getattr(schedule, "_parent_source", None),
        _force_loopy=True,
    )


# }}}
