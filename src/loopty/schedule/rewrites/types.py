"""Rewrite record data structures (Law, Origin, Added, Rewrite, Evidence, Refuted)."""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, fields, replace
from typing import Any

import islpy as isl
from lanky.ir import Var as _lanky_Var
from lanky.terms import init_args

from loopty.ir.expr import EXPR_NODE_TYPES
from loopty.ir.flow import access_relation, expr_text, free_names, statement_accesses
from loopty.ir.term import Access, Reduction, Stmt, Term
from loopty.ir.validate import validate
from loopty.schedule.helpers import IllegalCast, _set_over
from loopty.schedule.rewrites.helpers import _array_of, _indices_of, _same_field

#: The one lane that coverage looks at, any of them.
_LANE = "_lane"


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


def _undisputed(
    term: Term, step: str, *, assumed: Sequence[Any] = ()
) -> tuple[Any, ...]:
    """The decided facts of ``term``, none of which may be refuted."""
    from loopty.verify.decided import Outcome, require_decided
    from loopty.verify.typing import build_facts, decided_facts, refuted_text

    validate(term)
    raw_facts = build_facts(term, assumed) if assumed else decided_facts(term)
    facts = tuple(require_decided(raw_facts))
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

