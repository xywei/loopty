"""Run records, select/merge/order algorithms, and Tracer branch-joining mixin."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import islpy as isl
from lanky.terms import Subscript, Sum, Var, render

from loopty.ir.description import describe, description_of
from loopty.ir.description import fast_init_args as init_args
from loopty.ir.expr import (
    ADD_TYPES,
    CALL_TYPES,
    EXPR_NODE_TYPES,
    FLOORDIV_TYPES,
    POWER_TYPES,
    PRODUCT_TYPES,
    QUOTIENT_TYPES,
    REMAINDER_TYPES,
    Masked,
    Select,
)
from loopty.ir.flow import access_relation
from loopty.ir.term import Access, Binder, Reduction, Stmt
from loopty.ir.trace.guards import constraints_of
from loopty.ir.trace.messages import TraceError, _shown
from loopty.ir.trace.proxies import _reads_assignee
from loopty.ir.trace.reductions import (
    _index_tuple,
    accesses_in,
    join_exactness,
    lower_reductions,
    update_exactness,
)
from loopty.ir.trace.specs import _variable_names

if TYPE_CHECKING:
    from loopty.ir.trace.state import _Snapshot


@dataclass
class _Loop:
    """One open loop level: its iname, the variable, and its exclusive bound."""

    iname: str
    var: Var
    bound: Any
    owner: Any = None
    target: str | None = None
    where: str = ""
    state: _Snapshot | None = None
    #: What else bounds the loop, beside ``0 <= iname < bound``: the
    #: constraints of a polyhedral domain's fiber (see
    #: :meth:`SymDom.constraints_for`), as terms and as the isl text they
    #: render to.
    constraints: tuple[Any, ...] = ()
    texts: tuple[str, ...] = ()
    #: Which loop of the source this is, the same in every run of the body
    #: (:meth:`Tracer.site`), and the loop it is inside, by its key.
    key: Any = None
    parent: Any = None
    #: Every name the ``for`` binds, ``box, a, b`` for each of the three
    #: loops ``for box, a, b in R.dom`` opens: none of them is state the loop
    #: carries, since the ``for`` binds them all before each iteration.
    together: tuple[str, ...] = ()


@dataclass
class _Record:
    """One statement one run recorded, before the runs are joined."""

    key: Any
    stmt: Stmt
    source: Any
    path: tuple[tuple[int, bool, Any], ...]
    loops: tuple[_Loop, ...]


@dataclass
class _CallRecord:
    """One call one run made: the call, its path, and its points under a guard."""

    call: Any
    path: tuple[tuple[int, bool, Any], ...]
    points: Callable[[Any], tuple[Any, Any, Any]]


@dataclass
class _HeldRead:
    cell: Subscript
    where: str
    position: int
    inames: tuple[str, ...]


@dataclass
class _ReadUse:
    read: _HeldRead
    where: str
    position: int
    inames: tuple[str, ...]
    domain: isl.Set


def _overwrites_held(use: _ReadUse, writer: Stmt, between: bool) -> bool:
    """Whether some writer can reach the held cell during this capture's lifetime."""
    shared = 0
    for left, right in zip(use.inames, writer.inames, strict=False):
        if left != right:
            break
        shared += 1
    if not between and shared <= len(use.read.inames):
        return False
    cell = use.read.cell
    reads = access_relation(use.inames, use.domain, _index_tuple(cell.index))
    writes = access_relation(writer.inames, writer.domain, writer.assignee.indices)
    pairs = reads.apply_range(writes.reverse())
    for axis in range(shared):
        if axis >= len(use.read.inames):
            # Earlier iterations may take another branch or write after the use.
            earlier = pairs.order_gt(isl.dim_type.in_, axis, isl.dim_type.out, axis)
            if not earlier.is_empty():
                return True
        pairs = pairs.equate(isl.dim_type.in_, axis, isl.dim_type.out, axis)
    return between and not pairs.is_empty()


@dataclass
class _Evaluated:
    index: int
    path: tuple[tuple[int, bool, Any], ...]
    loops: tuple[_Loop, ...]
    where: str


@dataclass
class _Run:
    """What one run of the body recorded."""

    records: list[_Record] = dataclasses.field(default_factory=list)
    held_uses: list[_ReadUse] = dataclasses.field(default_factory=list)
    evaluations: dict[Any, _Evaluated] = dataclasses.field(default_factory=dict)
    calls: list[_CallRecord] = dataclasses.field(default_factory=list)
    children: dict[Any, list[tuple[str, Any]]] = dataclasses.field(default_factory=dict)
    binders: list[Binder] = dataclasses.field(default_factory=list)
    #: Every answer the run gave, by the condition's index.
    answers: dict[int, bool] = dataclasses.field(default_factory=dict)
    #: The generators lanky drove for sums in which the run asked a
    #: condition, kept so that each is told from the next by identity.
    sums: list[Any] = dataclasses.field(default_factory=list)


@dataclass
class _Entry:
    """Records of one place that are one statement: its path and its value."""

    path: tuple[tuple[int, bool, Any], ...]
    source: Any
    lowered: Any
    records: list[tuple[int, int]]
    chosen: frozenset[int] = frozenset()


@dataclass
class _Group:
    """The records of one place in the source that write one cell."""

    assignee: Access
    entries: list[_Entry] = dataclasses.field(default_factory=list)


class _EmptyPath(BaseException):
    """A run's path is empty: no point of its loops takes it."""


def _passed_one(argument: Any) -> tuple[Any, ...]:
    """What one argument of a call passes, as two records of the call compare it."""
    index = argument.index
    return (
        argument.param,
        argument.kind,
        argument.spelled,
        argument.array,
        argument.prefix,
        None if argument.kind == "function" else argument.value,
        argument.written,
        None if index is None else (index.array, index.prefix),
    )


def _passed(call: Any) -> tuple[Any, ...]:
    """What a call passes, every argument, as two records of the call compare it."""
    return tuple(_passed_one(argument) for argument in call.arguments)


#: The arithmetic a select goes inside of, so that it chooses between the
#: smallest parts that differ: ``vn * (a if c else b)``. Not a read, whose
#: indices isl has to read, and not a sum, whose domain is its own.
_SELECT_INSIDE = (
    ADD_TYPES
    | PRODUCT_TYPES
    | QUOTIENT_TYPES
    | FLOORDIV_TYPES
    | REMAINDER_TYPES
    | POWER_TYPES
    | CALL_TYPES
)


def _select(
    condition: Any,
    then: Any,
    then_lowered: Any,
    other: Any,
    other_lowered: Any,
    inside: frozenset[str] = frozenset(),
    within: frozenset[str] = frozenset(),
) -> Any:
    """``then if condition else other``, chosen where the two differ."""
    if _same(then_lowered, other_lowered):
        return then
    summed = _inside_sums(
        condition, then, then_lowered, other, other_lowered, inside, within
    )
    if summed is not None:
        return summed
    if (
        type(then) is type(other)
        and isinstance(then, _SELECT_INSIDE)
        and not isinstance(then, Sum)
        and type(then_lowered) is type(then)
        and type(other_lowered) is type(other)
    ):
        parts = [
            init_args(then),
            init_args(then_lowered),
            init_args(other),
            init_args(other_lowered),
        ]
        if len({len(part) for part in parts}) == 1:
            chosen = [
                _select_part(condition, *items, inside=inside, within=within)
                for items in zip(*parts, strict=True)
            ]
            if all(part is not _NO_SELECT for part in chosen):
                return type(then)(*chosen)
    return Select(condition, then, other)


def _inside_sums(
    condition: Any,
    then: Any,
    then_lowered: Any,
    other: Any,
    other_lowered: Any,
    inside: frozenset[str],
    within: frozenset[str],
) -> Any:
    """The select of two sums put inside them, or ``None`` where it cannot go."""
    if not inside:
        return None
    if isinstance(then, Sum) and isinstance(other, Sum):
        names = [var.name for var, _domain in then.binders]
        if (
            names != [var.name for var, _domain in other.binders]
            or not within.issuperset(names)
            or not _same(then.guard, other.guard)
            or not _alike_reductions(then_lowered, other_lowered)
        ):
            return None
        body = _select(
            condition,
            then.body,
            _unmasked(then_lowered.body),
            other.body,
            _unmasked(other_lowered.body),
            inside.difference(names),
            within,
        )
        return type(then)(then.binders, body, then.guard)
    if (
        isinstance(then, Reduction)
        and then is then_lowered
        and other is other_lowered
        and _alike_reductions(then, other)
        and within.issuperset(then.inames)
    ):
        rest = inside.difference(then.inames)
        mine, theirs = then.body, other.body
        if isinstance(mine, Masked) and isinstance(theirs, Masked):
            chosen = _select(
                condition, mine.then, mine.then, theirs.then, theirs.then, rest, within
            )
            body = Masked(mine.condition, chosen, mine.else_)
        else:
            body = _select(condition, mine, mine, theirs, theirs, rest, within)
        return dataclasses.replace(
            then, body=body, exactness=join_exactness(then.exactness, other.exactness)
        )
    return None


def _alike_reductions(one: Any, other: Any) -> bool:
    """Whether two recorded sums are one sum but for their terms."""
    return (
        isinstance(one, Reduction)
        and isinstance(other, Reduction)
        and one.op == other.op
        and one.inames == other.inames
        and one.unnarrowed == other.unnarrowed
        and _same(one.domain, other.domain)
        and _same(one.loop_domain, other.loop_domain)
        and isinstance(one.body, Masked) == isinstance(other.body, Masked)
        and (
            not isinstance(one.body, Masked)
            or _same(one.body.condition, other.body.condition)
        )
    )


def _unmasked(body: Any) -> Any:
    """A recorded sum's term without the mask its clause put on it."""
    return body.then if isinstance(body, Masked) else body


#: A part of a node no select can stand for: an operator, a name.
_NO_SELECT = object()


def _select_part(
    condition: Any,
    then: Any,
    then_lowered: Any,
    other: Any,
    other_lowered: Any,
    inside: frozenset[str] = frozenset(),
    within: frozenset[str] = frozenset(),
) -> Any:
    """One argument of a node, chosen as :func:`_select` chooses a value."""
    if _same(then_lowered, other_lowered):
        return then
    if isinstance(then, tuple) and isinstance(other, tuple):
        if not (len(then) == len(other) == len(then_lowered) == len(other_lowered)):
            return _NO_SELECT
        chosen = [
            _select_part(condition, *items, inside=inside, within=within)
            for items in zip(then, then_lowered, other, other_lowered, strict=True)
        ]
        if any(part is _NO_SELECT for part in chosen):
            return _NO_SELECT
        return tuple(chosen)
    if isinstance(then, tuple | str) or isinstance(other, tuple | str):
        return _NO_SELECT
    return _select(condition, then, then_lowered, other, other_lowered, inside, within)


def _same(one: Any, other: Any) -> bool:
    """Whether two values the trace computed are the same, as syntax."""
    if one is other:
        return True
    if isinstance(one, Reduction) or isinstance(other, Reduction):
        return (
            type(one) is type(other)
            and one.op == other.op
            and one.inames == other.inames
            and one.exactness == other.exactness
            and _same(one.domain, other.domain)
            and _same(one.loop_domain, other.loop_domain)
            and _same(one.body, other.body)
        )
    if isinstance(one, EXPR_NODE_TYPES) or isinstance(other, EXPR_NODE_TYPES):
        return type(one) is type(other) and _same(init_args(one), init_args(other))
    if isinstance(one, tuple | list) or isinstance(other, tuple | list):
        return (
            type(one) is type(other)
            and len(one) == len(other)
            and all(_same(a, b) for a, b in zip(one, other, strict=True))
        )
    if dataclasses.is_dataclass(one) and not isinstance(one, type):
        # An Access, say: its generated == would compare the indices with
        # lanky's ==, which builds a proposition.
        return type(one) is type(other) and all(
            _same(getattr(one, field.name), getattr(other, field.name))
            for field in dataclasses.fields(one)
        )
    sets = isl.Set | isl.BasicSet
    if isinstance(one, sets) or isinstance(other, sets):
        return (
            type(one) is type(other)
            and one.get_space() == other.get_space()
            and bool(one.is_equal(other))
        )
    if type(one) is not type(other):
        return False
    try:
        return bool(one == other)
    except Exception:  # noqa: BLE001 - what cannot be compared is not the same
        return False


def _interleaved(runs: Sequence[Sequence[Any]]) -> list[Any]:
    """One order of the children of a loop, from each run's order of them."""
    order: list[Any] = []
    for run in runs:
        pending: list[Any] = []
        for child in run:
            if child in order:
                place = order.index(child)
                order[place:place] = pending
                pending = []
            else:
                pending.append(child)
        order.extend(pending)
    return order


def _choice_hint() -> str:
    """How a body chooses a value without a branch: :func:`loopty.math.where`."""
    return (
        "where(c, a, b) from loopty.math (from loopty.math import where), which "
        "chooses without branching"
    )


def _alike(one: _Entry, other: _Entry) -> bool:
    """Whether two records of a place are under one path: the same answers."""
    return {index: value for index, value, _term in one.path} == {
        index: value for index, value, _term in other.path
    }


def _shown_stmt(stmt: Stmt) -> str:
    """A statement as a message names it: its text and its line."""
    text = stmt.text or f"the write to {stmt.assignee.array}"
    return f"{text} ({stmt.where})" if stmt.where else text


def _closed_choice_message(stmt: Stmt, condition: Any, where: str) -> str:
    """Why a statement that a branch inside a closed loop decides is refused."""
    at = f" at {where}" if where else ""
    return (
        f"{_shown_stmt(stmt)} rests on which way the branch on "
        f"{_shown(condition)!r}{at} went, inside a loop that has closed before "
        "it: natively it is what the loop's last iteration chose, and tracing "
        "runs the loop's body once, at a generic point, so it cannot tell "
        "which. Write what the branch chooses into an array inside the loop, "
        "and read that cell after it, or make the choice after the loop"
    )


def _stale_condition_message(
    condition: Any, where: str, writer: Stmt, reader: Stmt, looped: bool
) -> str:
    """Why a branch that writes an array its condition reads is refused."""
    at = f" at {where}" if where else ""
    array = writer.assignee.array
    if writer is reader:
        written = f"writes {array} itself, in a loop opened after the if"
    elif looped:
        written = (
            f"{_shown_stmt(writer)} writes {array} in a loop opened after the "
            "if, whose next pass runs it after the write"
        )
    else:
        written = f"{_shown_stmt(writer)} writes {array} after the if and before it"
    return (
        f"{_shown_stmt(reader)} is under the condition {_shown(condition)!r}"
        f"{at}, which reads {array}, and {written}. Python tests the condition "
        "once, at the if, and the compiled kernel tests it again at each "
        "statement under it, so after that write the two can take different "
        f"branches. Choose the value in one statement, '... if "
        f"{_shown(condition)} else ...', or write what the branch computes "
        f"into an array other than {array}"
    )


def _arrays_read(condition: Any) -> frozenset[str]:
    """The arrays ``condition`` reads, by name."""
    return frozenset(access.array for access in accesses_in(condition))


class _JoinMixin:
    """Joining branch runs of a trace into one term."""

    def joined(self: Any) -> tuple[list[Stmt], list[Any]]:
        """The statements and the calls of every run, joined into one term."""
        runs = self._done
        groups: list[_Group] = []
        by_place: dict[Any, list[_Group]] = {}
        for number, run in enumerate(runs):
            for index, record in enumerate(run.records):
                candidates = by_place.setdefault(record.key, [])
                group = next(
                    (
                        known
                        for known in candidates
                        if _same(known.assignee, record.stmt.assignee)
                    ),
                    None,
                )
                if group is None:
                    group = _Group(record.stmt.assignee)
                    candidates.append(group)
                    groups.append(group)
                group.entries.append(
                    _Entry(
                        record.path,
                        record.source,
                        record.stmt.expr,
                        [(number, index)],
                    )
                )
        finals: list[tuple[_Record, _Entry]] = []
        final_of: dict[tuple[int, int], int] = {}
        for group in groups:
            for entry in self._merged(group.entries):
                for key in entry.records:
                    final_of[key] = len(finals)
                number, index = entry.records[0]
                finals.append((runs[number].records[index], entry))
        self._refuse_unjoined_sum_branches(finals)
        self._refuse_closed_choices(finals)
        self._refuse_stale_conditions(final_of, finals)
        self._refuse_held_reads()
        erased = self._erased_evaluations(finals)
        orders, eval_orders = self._orders(final_of, finals, erased)
        self.evaluations = self._evaluation_stmts(erased, eval_orders)
        ranked = sorted(range(len(finals)), key=lambda final: orders[final])
        ids = {final: f"S{rank}" for rank, final in enumerate(ranked)}
        # A temporary's first writer is its generated initialization. Use
        # the same convention as a program so storage transforms recognize it.
        pending = set(self.temporaries) - self._uninitialized_temps
        for final in ranked:
            name = finals[final][0].stmt.assignee.array
            if name in pending:
                ids[final] = f"{name}.zeros"
                pending.remove(name)
        stmts: list[Stmt] = []
        for final in ranked:
            record, entry = finals[final]
            built = self._built(record, entry.path, entry.source)
            unrolled = tuple(
                dict.fromkeys(
                    item
                    for number, index in entry.records
                    for item in runs[number].records[index].stmt.unrolled
                )
            )
            self._refuse_selects_outside_sums(built)
            stmts.append(
                dataclasses.replace(
                    built, id=ids[final], order=orders[final], unrolled=unrolled
                )
            )
        calls = self._joined_calls(final_of, ids, ranked)
        return stmts, calls

    def _refuse_unjoined_sum_branches(
        self: Any, finals: Sequence[tuple[_Record, _Entry]]
    ) -> None:
        """Refuse a statement left under a condition on a sum's binder."""
        for record, entry in finals:
            for index, _value, _term in entry.path:
                if self.binders_mentioned(index):
                    raise TraceError(self._unjoined_message(index, record.stmt))

    def _refuse_selects_outside_sums(self: Any, stmt: Stmt) -> None:
        """Refuse a select whose condition mentions a binder of no sum around it."""
        index_of = {
            id(condition): index
            for index, (condition, _where) in enumerate(self.conditions)
        }

        def visit(node: Any, bound: frozenset[str]) -> None:
            if isinstance(node, Reduction):
                visit(node.body, bound | set(node.inames))
                return
            if isinstance(node, Select) and not isinstance(node, Masked):
                loose = (
                    (_variable_names(node.condition) & self.binders)
                    - bound
                    - set(stmt.inames)
                )
                if loose:
                    index = index_of.get(id(node.condition))
                    if index is None:
                        index = next(
                            (
                                known
                                for known, (condition, _where) in enumerate(
                                    self.conditions
                                )
                                if _same(condition, node.condition)
                            ),
                            None,
                        )
                    if index is not None and index in self.in_sums:
                        raise TraceError(self._unjoined_message(index, stmt))
            if isinstance(node, EXPR_NODE_TYPES):
                for arg in init_args(node):
                    visit(arg, bound)
            elif isinstance(node, tuple | list):
                for item in node:
                    visit(item, bound)

        visit(stmt.expr, frozenset())

    def _unjoined_message(self: Any, index: int, stmt: Stmt) -> str:
        """Why a branch in a sum's term that the runs could not join is refused."""
        condition, where = self.conditions[index]
        binders, line = self.in_sums[index]
        return (
            f"{_shown_stmt(stmt)} rests on the condition {_shown(condition)!r} at "
            f"{where}, asked inside the sum over {', '.join(binders)} at "
            f"{line}, and the two "
            "ways it goes differ in more than the value of its term: in which "
            "points the sum adds, or how it is bounded. Put a condition on "
            "which points count in the generator's if clause, written with "
            "'&', '|' and '~' rather than 'and', 'or' and 'not': "
            "reduce_sum(t for k in D if (a) | (b)); and choose a value in the "
            f"term with {_choice_hint()}"
        )

    def _refuse_held_reads(self: Any) -> None:
        """Find a write between the source read and its reevaluation in the term."""
        if not any(run.held_uses for run in self._done):
            return
        writers: dict[str, list[tuple[_Run, int, Stmt]]] = {}
        for run in self._done:
            for index, record in enumerate(run.records):
                writers.setdefault(record.stmt.assignee.array, []).append(
                    (run, index, record.stmt)
                )
        for run in self._done:
            for use in run.held_uses:
                cell = use.read.cell
                for other, index, writer in writers.get(cell.aggregate.name, ()):
                    between = other is run and use.read.position <= index < use.position
                    if _overwrites_held(use, writer, between):
                        raise TraceError(
                            f"{render(cell)} was read at {use.read.where} and its "
                            f"value is used at {use.where}. {_shown_stmt(writer)} "
                            "can overwrite that cell before the term reads it "
                            "again. Copy the value into a separate array before "
                            "the write and use that saved cell"
                        )

    def _erased_evaluations(
        self: Any, finals: Sequence[Any]
    ) -> dict[Any, _Evaluated]:
        """Conditions whose reads disappeared when the branches were joined."""
        retained: set[tuple] = set()
        for record, entry in finals:
            loops = tuple(loop.iname for loop in record.loops)
            path = tuple(answer[:2] for answer in entry.path)
            for position, (index, _answer) in enumerate(path):
                retained.add((index, loops, path[:position]))
            for index in entry.chosen:
                retained.add((index, loops, path))
        erased: dict[Any, _Evaluated] = {}
        for run in self._done:
            for key, event in run.evaluations.items():
                loops = tuple(loop.iname for loop in event.loops)
                path = tuple(answer[:2] for answer in event.path)
                if (event.index, loops, path) not in retained:
                    erased.setdefault(key, event)
        return erased

    def _evaluation_stmts(
        self: Any,
        events: Mapping[Any, _Evaluated],
        orders: Mapping[Any, tuple[int, ...]],
    ) -> tuple[Stmt, ...]:
        """Rebuild each discarded test over the path *before* Python asked it."""
        stmts: list[Stmt] = []
        saved = self.loops, self.building, self.finishing
        self.finishing = True
        try:
            for key in sorted(events, key=orders.__getitem__):
                event = events[key]
                condition = self.conditions[event.index][0]
                self.loops = list(event.loops)
                self.building = self.guard_of(event.path)
                stmts.append(
                    Stmt(
                        id=f"G{len(stmts)}",
                        inames=self.inames,
                        domain=self.domain(),
                        assignee=Access("", ()),
                        expr=lower_reductions(condition, self, where=event.where),
                        kind="evaluate",
                        guard=self.building,
                        where=event.where,
                        order=orders[key],
                        loop_domain=(
                            self.loop_domain() if self.building is not None else None
                        ),
                        path=self.path_sets(event.path),
                        unnarrowed=self.unnarrowed(),
                        text=f"if {_shown(condition)}",
                    )
                )
        finally:
            self.loops, self.building, self.finishing = saved
        return tuple(stmts)

    def _merged(
        self: Any, entries: Sequence[_Entry], select: bool = True
    ) -> list[_Entry]:
        """``entries`` joined two at a time until no two join."""
        out = list(entries)
        while True:
            found = next(
                (
                    (first, second, both)
                    for alike in (True, False)
                    for first in range(len(out))
                    for second in range(first + 1, len(out))
                    if alike == _alike(out[first], out[second])
                    for both in (self._join_two(out[first], out[second], select),)
                    if both is not None
                ),
                None,
            )
            if found is None:
                return out
            first, second, both = found
            out[first] = both
            del out[second]

    def _join_two(
        self: Any, one: _Entry, other: _Entry, select: bool
    ) -> _Entry | None:
        """The one statement two records of a place are, or ``None``."""
        mine = {index: value for index, value, _term in one.path}
        theirs = {index: value for index, value, _term in other.path}
        if mine.keys() != theirs.keys():
            return None
        apart = [index for index in mine if mine[index] != theirs[index]]
        records = [*one.records, *other.records]
        chosen = one.chosen | other.chosen
        if not apart:
            if _same(one.lowered, other.lowered):
                return _Entry(one.path, one.source, one.lowered, records, chosen)
            return None
        if len(apart) > 1:
            return None
        (index,) = apart
        path = tuple(answer for answer in one.path if answer[0] != index)
        if _same(one.lowered, other.lowered):
            return _Entry(path, one.source, one.lowered, records, chosen)
        if not select or not self._chooses(index):
            return None
        then, otherwise = (one, other) if mine[index] else (other, one)
        condition = self.conditions[index][0]
        inside = self.binders_mentioned(index)
        within = frozenset(self.in_sums.get(index, ((), ""))[0])
        source = _select(
            condition,
            then.source,
            then.lowered,
            otherwise.source,
            otherwise.lowered,
            inside,
            within,
        )
        lowered = _select(
            condition,
            then.lowered,
            then.lowered,
            otherwise.lowered,
            otherwise.lowered,
            inside,
            within,
        )
        return _Entry(path, source, lowered, records, chosen | {index})

    def binders_mentioned(self: Any, index: int) -> frozenset[str]:
        """The binders of the sums condition ``index`` was asked in that it mentions."""
        binders, _line = self.in_sums.get(index, ((), ""))
        if not binders:
            return frozenset()
        return frozenset(binders) & _variable_names(self.conditions[index][0])

    def _chooses(self: Any, index: int) -> bool:
        """Whether condition ``index`` can choose a value: isl states neither answer."""
        return not constraints_of(self.literal(index, True), self) and not (
            constraints_of(self.literal(index, False), self)
        )

    def _built(
        self: Any,
        record: _Record,
        path: Sequence[tuple[int, bool, Any]],
        source: Any,
    ) -> Stmt:
        """``record``'s statement with the value ``source``, under ``path``."""
        saved = self.loops, self.building, self.finishing
        self.loops = list(record.loops)
        self.building = self.guard_of(path)
        self.finishing = True
        try:
            stmt = record.stmt
            captured_lets: list[Any] = []
            seen_lets: set[int] = set()
            expr = lower_reductions(
                source,
                self,
                where=stmt.where,
                captured_lets=captured_lets,
                seen_lets=seen_lets,
            )
            assignee = stmt.assignee
            kind = "accumulate" if _reads_assignee(expr, assignee) else "assign"
            guard = self.building
            exactness = (
                update_exactness(expr, assignee, guard, self)
                if kind == "accumulate"
                else None
            )
            return dataclasses.replace(
                stmt,
                expr=expr,
                kind=kind,
                guard=guard,
                domain=self.domain(),
                loop_domain=self.loop_domain() if guard is not None else None,
                unnarrowed=self.unnarrowed(),
                exactness=exactness,
                path=self.path_sets(path),
                lets=tuple(captured_lets),
            )
        finally:
            self.loops, self.building, self.finishing = saved

    def _refuse_closed_choices(
        self: Any, finals: Sequence[tuple[_Record, _Entry]]
    ) -> None:
        """Refuse a statement that a branch inside a closed loop decides."""
        runs = self._done
        for record, entry in finals:
            path = {index: value for index, value, _term in entry.path}
            recorded = {number for number, _index in entry.records}
            for number, run in enumerate(runs):
                if number in recorded:
                    continue
                answers = run.answers
                if any(answers.get(index) != value for index, value in path.items()):
                    continue
                other = runs[entry.records[0][0]].answers
                apart = [
                    index
                    for index in sorted({*other, *answers})
                    if other.get(index) != answers.get(index)
                ]
                if not apart:
                    continue
                condition, where = self.conditions[apart[0]]
                raise TraceError(
                    _closed_choice_message(record.stmt, condition, where)
                )

    def _refuse_stale_conditions(
        self: Any,
        final_of: Mapping[tuple[int, int], int],
        finals: Sequence[tuple[_Record, _Entry]],
    ) -> None:
        """Refuse a condition on an array that a write under it changes."""
        reads = {
            index: _arrays_read(condition)
            for index, (condition, _where) in enumerate(self.conditions)
        }
        if not any(reads.values()):
            return
        sequences: dict[Any, list[list[Any]]] = {}
        for number, run in enumerate(self._done):
            for parent, children in run.children.items():
                seen: list[Any] = []
                for kind, ident in children:
                    child = (
                        ("stmt", final_of[(number, ident)])
                        if kind == "stmt"
                        else (kind, ident)
                    )
                    if child not in seen:
                        seen.append(child)
                sequences.setdefault(parent, []).append(seen)
        position: dict[tuple[Any, Any], int] = {}
        for parent, runs in sequences.items():
            for place, child in enumerate(_interleaved(runs)):
                position[(parent, child)] = place

        def chain(parent: Any, child: Any) -> tuple[int, ...]:
            out = [position[(parent, child)]]
            while parent is not None:
                above = self._loop_parents[parent]
                out.append(position[(above, ("loop", parent))])
                parent = above
            return tuple(reversed(out))

        asks: dict[int, list[tuple[int, ...]]] = {}
        for parent, child in position:
            if child[0] == "cond":
                asks.setdefault(child[1], []).append(chain(parent, child))
        placed = []
        for final, (record, entry) in enumerate(finals):
            parent = record.loops[-1].key if record.loops else None
            placed.append((chain(parent, ("stmt", final)), record, entry))
        for at, record, entry in placed:
            used = {index for index, _value, _term in entry.path} | entry.chosen
            for index in sorted(used):
                if not reads[index]:
                    continue
                before = [
                    ask
                    for ask in asks.get(index, ())
                    if ask[:-1] == at[: len(ask) - 1] and ask < at
                ]
                if not before:
                    continue
                ask = max(before)
                depth = len(ask) - 1
                for written, writer, _entry in placed:
                    if writer.stmt.assignee.array not in reads[index]:
                        continue
                    if written[:depth] != ask[:depth] or written < ask:
                        continue
                    shared = (
                        written[depth] == at[depth]
                        and len(written) > depth + 1
                        and len(at) > depth + 1
                    )
                    if written < at or shared:
                        condition, where = self.conditions[index]
                        raise TraceError(
                            _stale_condition_message(
                                condition,
                                where,
                                writer.stmt,
                                record.stmt,
                                looped=shared and not written < at,
                            )
                        )

    def _orders(
        self: Any,
        final_of: Mapping[tuple[int, int], int],
        finals: Sequence[Any],
        evaluations: Mapping[Any, _Evaluated],
    ) -> tuple[dict[int, tuple[int, ...]], dict[Any, tuple[int, ...]]]:
        """The position of each joined statement in the loop tree of the source."""
        sequences: dict[Any, list[list[Any]]] = {}
        for number, run in enumerate(self._done):
            for parent, children in run.children.items():
                seen: list[Any] = []
                for kind, ident in children:
                    if kind == "cond" or (
                        kind == "evaluation" and ident not in evaluations
                    ):
                        continue
                    joined = final_of[(number, ident)] if kind == "stmt" else ident
                    child = (kind, joined)
                    if child not in seen:
                        seen.append(child)
                sequences.setdefault(parent, []).append(seen)
        position: dict[tuple[Any, Any], int] = {}
        for parent, runs in sequences.items():
            for place, child in enumerate(_interleaved(runs)):
                position[(parent, child)] = place

        def ordered(loops: Any, child: Any) -> tuple[int, ...]:
            parent = loops[-1].key if loops else None
            chain = [position[(parent, child)]]
            while parent is not None:
                above = self._loop_parents[parent]
                chain.append(position[(above, ("loop", parent))])
                parent = above
            return tuple(reversed(chain))

        return (
            {
                i: ordered(record.loops, ("stmt", i))
                for i, (record, _) in enumerate(finals)
            },
            {
                key: ordered(event.loops, ("evaluation", key))
                for key, event in evaluations.items()
            },
        )

    def _joined_calls(
        self: Any,
        final_of: Mapping[tuple[int, int], int],
        ids: Mapping[int, str],
        ranked: Sequence[int],
    ) -> list[Any]:
        """Every run's calls, one per label, made where its joined path holds."""
        rank = {final: place for place, final in enumerate(ranked)}
        labels: dict[str, list[tuple[int, _CallRecord]]] = {}
        for number, run in enumerate(self._done):
            for record in run.calls:
                labels.setdefault(record.call.label, []).append((number, record))
        out: list[Any] = []
        for records in labels.values():
            first = records[0][1]
            entries = self._merged(
                [
                    _Entry(record.path, None, _passed(record.call), [(number, place)])
                    for place, (number, record) in enumerate(records)
                ],
                select=False,
            )
            for entry in entries[1:]:
                if not _same(entry.lowered, entries[0].lowered):
                    raise TraceError(
                        self._calls_apart_message(
                            records[entries[0].records[0][1]],
                            records[entry.records[0][1]],
                        )
                    )
            pieces: tuple[Any, ...] = ()
            if len(entries) == 1:
                path = entries[0].path
            else:
                shared = set.intersection(
                    *(
                        {(index, value) for index, value, _term in entry.path}
                        for entry in entries
                    )
                )
                path = tuple(
                    answer for answer in entries[0].path if answer[:2] in shared
                )
                pieces = tuple(
                    first.points(self.guard_of(entry.path)) for entry in entries
                )
            domain, loop_domain, unnarrowed = first.points(self.guard_of(path))
            unstated = tuple(
                dict.fromkeys(
                    (*unnarrowed, *(part for piece in pieces for part in piece[2]))
                )
            )
            paths = tuple(piece[0] for piece in pieces) if not unstated else ()
            if paths:
                # All pieces came from first.points with the same names, bounds
                # and reflections. Their guards differ. Keep exactly that source
                # disjunction when isl simplifies the union for its decision.
                domain = paths[0]
                for points in paths[1:]:
                    domain = domain.union(points)
                descriptions = [description_of(points) for points in paths]
                if all(part is not None for part in descriptions):
                    domain = describe(
                        domain,
                        dataclasses.replace(
                            descriptions[0],
                            disjuncts=tuple(
                                d for part in descriptions for d in part.disjuncts
                            ),
                        ),
                    )
                loop_domain = pieces[0][1]
            finals = {
                final_of[(number, int(stmt_id[1:]))]
                for number, record in records
                for stmt_id in record.call.statements
            }
            out.append(
                dataclasses.replace(
                    first.call,
                    domain=domain,
                    loop_domain=loop_domain,
                    unnarrowed=unstated,
                    paths=paths,
                    statements=tuple(
                        ids[final] for final in sorted(finals, key=rank.get)
                    ),
                )
            )
        return out

    def _calls_apart_message(
        self: Any, one: tuple[int, _CallRecord], other: tuple[int, _CallRecord]
    ) -> str:
        """Why a call two paths pass different arguments is refused."""
        (number, mine), (theirs_number, theirs) = one, other
        call = mine.call
        param, this, that = next(
            (
                (a.param, a.spelled, b.spelled)
                for a, b in zip(call.arguments, theirs.call.arguments, strict=False)
                if not _same(_passed_one(a), _passed_one(b))
            ),
            ("", "", ""),
        )
        mine_answers = self._done[number].answers
        their_answers = self._done[theirs_number].answers
        apart = [
            index
            for index in sorted({*mine_answers, *their_answers})
            if mine_answers.get(index) != their_answers.get(index)
        ]
        branch = ""
        if apart:
            condition, where = self.conditions[apart[0]]
            branch = f", by the branch on {_shown(condition)!r} at {where}"
        one_call, other_call = (
            f"{call.callee}({', '.join(a.spelled for a in made.arguments)})"
            for made in (call, theirs.call)
        )
        return (
            f"the call of {call.callee} at {call.where} is passed {this} for its "
            f"{param} on one path and {that} on another{branch}. A call's facts, "
            "and what is checked before it runs, are about the one value each "
            "argument has, so each path has to make a call of its own: call "
            f"{call.callee} on each branch, '{one_call}' on one and "
            f"'{other_call}' on the other"
        )
