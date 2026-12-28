"""Schedule cast obligations: monotonicity, work-item goals, and bijectivity."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import islpy as isl
from lanky.ir import Var as _lanky_Var
from lanky.prelude import Int
from lanky.terms import Comparison, LogicalNot, Var, conjuncts, render

from loopty.ir import flow
from loopty.ir.description import Unstatable, conjunction
from loopty.ir.expr import VAR_TYPES
from loopty.ir.term import Stmt, Term
from loopty.verify.hypotheses import substitute

from .access import lexicographically_before
from .claim import (
    Claim,
    _added,
    _affine,
    _cell,
    _described,
    _equal,
    _lanky_obligations,
    _renamed,
    _said,
)
from .core import _counterexample, _declined, _obligation, _point
from .hints import _functional_form
from .ordering import _footprint_place


def _schedule_module() -> Any:
    """:mod:`loopty.schedule`, imported when a cast is stated (it imports this one)."""
    from loopty import schedule

    return schedule


def _time(
    coords: Mapping[str, tuple[str, ...]],
    order: Sequence[str],
    tags: Mapping[str, str],
    stmt_id: str,
    values: Mapping[str, Any],
    unordered: frozenset[str] = frozenset(),
) -> list[Any]:
    """A statement's time vector at ``values``, as :func:`loopty.schedule._time_map`."""
    schedule = _schedule_module()
    layout = schedule._Layout(stmt_ids=tuple(coords), coords=dict(coords))
    nests = schedule._nests(layout, order, dict(tags), unordered)
    coefficients = schedule._coefficients(layout.stmt_ids, nests)
    depth = max((len(nest) for nest in nests.values()), default=0)
    nest = nests[stmt_id]
    out: list[Any] = []
    for level, iname in enumerate(nest):
        out.append(coefficients[stmt_id][level])
        out.append(values[iname])
    out.append(coefficients[stmt_id][len(nest)])
    return out + [0] * (2 * depth + 1 - len(out))


def _relation(
    step: Any,
    stmt_id: str,
    before: Mapping[str, Any],
    after: Mapping[str, Any],
    term: Term | None = None,
) -> Any:
    """One step's map of one statement, as a proposition between its coordinates."""
    parts: list[Any] = []
    inputs: tuple[str, ...] = ()
    if stmt_id in step.isl_maps:
        written = step.maps.get(stmt_id)
        if written is None:
            said = stmt_id if term is None else _said(term, stmt_id)
            raise Unstatable(
                f"{step.text} moves {said} by the part of its map over the loops "
                "it runs in, which isl computed"
            )
        inputs = written.inputs
        parts.append(written.relation(before, after))
    for name in step.old[stmt_id]:
        if name not in inputs:
            parts.append(Comparison(after[name], "==", before[name]))
    return conjunction(parts)


def _chain(
    claim: Claim,
    origin: Any,
    stmt: Stmt,
    steps: Sequence[Any],
    tag: str,
) -> list[dict[str, Any]]:
    """One instance of ``stmt`` through ``steps``: its coordinates at every stage."""
    names = origin._origin_layout.coords[stmt.id]
    coords = claim.coordinates(names, tag)
    domain = _described(stmt.domain, f"the loops of {_said(origin._term, stmt.id)}")
    claim.hypotheses.append(domain.predicate(coords))
    stages = [dict(zip(names, coords, strict=True))]
    for k, step in enumerate(steps, start=1):
        after = dict(
            zip(
                step.new[stmt.id],
                claim.coordinates(step.new[stmt.id], f"{tag}{k}"),
                strict=True,
            )
        )
        relation = _relation(step, stmt.id, stages[-1], after, origin._term)
        after, relation = _kept(claim, after, relation)
        claim.hypotheses.append(relation)
        stages.append(after)
    return stages


def _kept(
    claim: Claim, after: dict[str, Any], relation: Any
) -> tuple[dict[str, Any], Any]:
    """A stage's loops its step's map equates with a name before it, as that name."""
    fresh = {var.name for var in after.values()}
    table: dict[str, Any] = {}
    rest = []
    for part in conjuncts(relation):
        copy = _copy(part, fresh, table)
        if copy is None:
            rest.append(part)
        else:
            table[copy[0]] = copy[1]
    if not table:
        return after, relation
    claim.coords = [var for var in claim.coords if var.name not in table]
    kept = {loop: table.get(var.name, var) for loop, var in after.items()}
    return kept, conjunction([substitute(part, table) for part in rest])


def _copy(
    part: Any, fresh: set[str], table: Mapping[str, Any]
) -> tuple[str, Any] | None:
    """``(name, value)`` for a conjunct ``new == old``: ``new`` fresh, ``old`` not."""
    if not (isinstance(part, Comparison) and part.operator == "=="):
        return None
    for new, old in ((part.left, part.right), (part.right, part.left)):
        if (
            isinstance(new, VAR_TYPES)
            and new.name in fresh
            and new.name not in table
            and isinstance(old, VAR_TYPES)
            and old.name not in fresh
        ):
            return new.name, old
    return None


def _classes(origin: Any) -> list[tuple[Stmt, Stmt, tuple, tuple]]:
    """Every pair of accesses a dependence can join, as the checker lists them."""
    schedule = _schedule_module()
    term = origin._term
    updating = {(dep.source, dep.sink) for dep in origin._updates}
    out = []
    for a in term.stmts:
        for b in term.stmts:
            for first in schedule._accesses(a, term):
                for second in schedule._accesses(b, term):
                    if first[1] != second[1] or len(first[2]) != len(second[2]):
                        continue
                    if first[0] == "read" and second[0] == "read":
                        continue
                    if (a.id, b.id) in updating and schedule._updating(
                        a, b, first[1], term
                    ):
                        continue
                    out.append((a, b, first, second))
    return out


def _same_cell(
    origin: Any,
    a: Stmt,
    b: Stmt,
    first: Sequence[Any],
    second: Sequence[Any],
    at_a: Mapping[str, Any],
    at_b: Mapping[str, Any],
    array: str | None = None,
) -> Any:
    """The two accesses touch one cell, axis by axis, as the checker reads it."""
    schedule = _schedule_module()
    scope_vars = (
        tuple(Var(iname) for iname in origin._term.scope_of(array))
        if array is not None
        else ()
    )
    if scope_vars:
        first = (*scope_vars, *first)
        second = (*scope_vars, *second)
    if not all(_affine(index) for index in (*first, *second)):
        return True
    params = set(origin._params) | set(origin._term.sizes)
    names_a = origin._origin_layout.coords[a.id]
    names_b = origin._origin_layout.coords[b.id]
    renaming_a = {name: _lanky_Var(f"x{k}'") for k, name in enumerate(names_a)}
    renaming_b = {name: _lanky_Var(f"y{k}'") for k, name in enumerate(names_b)}
    allowed_a = {f"x{k}'" for k in range(len(names_a))} | params
    allowed_b = {f"y{k}'" for k in range(len(names_b))} | params
    parts = []
    for left, right in zip(first, second, strict=True):
        if (
            schedule._index_text(left, renaming_a, allowed_a) is None
            or schedule._index_text(right, renaming_b, allowed_b) is None
        ):
            continue
        parts.append(
            Comparison(
                substitute(plain(left), dict(at_a)),
                "==",
                substitute(plain(right), dict(at_b)),
            )
        )
    return conjunction(parts)


def _concurrent_update_obligation(
    origin: Any, steps: Sequence[Any], array: str, witness: tuple
) -> Any:
    """Distinct updates to the same cell must run at different ordered times on the same
    work item."""
    from loopty.ir.term import commuting_op

    term = origin._term
    gone = set(origin._gone).union(*(s.gone for s in steps))
    writers = [
        (stmt, op)
        for stmt in term.stmts
        if stmt.id not in gone
        and stmt.assignee.array == array
        and (op := commuting_op(stmt, term)) is not None
    ]
    if any(_schedule_module()._unread(stmt.assignee.indices) for stmt, _ in writers):
        raise Unstatable(
            f"an update of {array} has an index isl cannot read exactly"
        )
    step = steps[-1]
    (source_id, source), (sink_id, sink), params = witness
    parts = []
    counterexample = None
    for a, op_a in writers:
        for b, op_b in writers:
            if op_a != op_b:
                continue
            claim = Claim(term)
            claim.hypotheses.extend(step.assumptions)
            first = _chain(claim, origin, a, steps, "a")
            second = _chain(claim, origin, b, steps, "b")
            claim.hypotheses.append(
                lexicographically_before(
                    _stage_time(origin, steps, 0, a.id, first[0]),
                    _stage_time(origin, steps, 0, b.id, second[0]),
                )
            )
            scope_vars = tuple(Var(iname) for iname in term.scope_of(array))
            a_indices = (
                (*scope_vars, *a.assignee.indices) if scope_vars else a.assignee.indices
            )
            b_indices = (
                (*scope_vars, *b.assignee.indices) if scope_vars else b.assignee.indices
            )
            claim.hypotheses.append(
                _equal(
                    [substitute(plain(i), first[0]) for i in a_indices],
                    [substitute(plain(i), second[0]) for i in b_indices],
                )
            )
            times = _equal(
                _stage_time(origin, steps, len(steps), a.id, first[-1]),
                _stage_time(origin, steps, len(steps), b.id, second[-1]),
            )
            goals = [LogicalNot(times)]
            if step.work is not None:
                goals.append(
                    _work_item_goal(
                        claim, step.work, (a.id, "", first[-1]), (b.id, "", second[-1])
                    )
                )
            label = f"updates of {array} by {_said(term, a.id)} and {_said(term, b.id)}"
            part = _lanky_obligations().Part(
                f"updates_{len(parts)}", label, claim.close(conjunction(goals))
            )
            parts.append(part)
            if (a.id, b.id) == (source_id, sink_id):
                try:
                    values = dict(params)
                    values |= _stages(origin, a, steps, source, params, "a", part)
                    values |= _stages(origin, b, steps, sink, params, "b", part)
                except (Unstatable, isl.Error, KeyError, ValueError):
                    continue
                text = _pair_text(origin, (source_id, source), (sink_id, sink), params)
                counterexample = _counterexample(part, values, text)
    return _obligation(parts, counterexample, refuted=True)


def _class_label(term: Term, a: Stmt, b: Stmt, first: tuple, second: tuple) -> str:
    """``u[t, i - 1] read by ..."""
    second_cell = _cell(term, b, second[1], second[2])
    first_cell = (
        "the same cell" if _added(a) else _cell(term, a, first[1], first[2])
    )
    verb = {
        ("write", "read"): ("read", "written"),
        ("read", "write"): ("overwritten", "read"),
        ("write", "write"): ("written again", "written"),
    }[first[0], second[0]]
    return (
        f"{second_cell} {verb[0]} by {_said(term, b.id)} after {first_cell} is "
        f"{verb[1]} by "
        + ("the same statement" if a.id == b.id else _said(term, a.id))
    )


@dataclass
class _RefusalBindings:
    """Actual fresh variables and access sites in the independently stated parts."""

    work: dict[str, dict[str, str]] = field(default_factory=dict)
    body_values: dict[str, dict[str, int]] = field(default_factory=dict)
    within: dict[str, tuple] = field(default_factory=dict)
    extra: dict[str, tuple[tuple[str, ...], ...]] = field(default_factory=dict)


def cast_obligation(cast: Any) -> Any:
    """A cast fact of a schedule, stated for Lean (:class:`loopty.schedule.Cast`)."""
    origin = cast.schedule
    steps = tuple(cast.steps)
    # Logical parameters can have different fresh names in isl and Lean.
    # Record them as the independent part is stated, for concrete replay.
    bindings = _RefusalBindings()
    try:
        if cast.kind == "disjoint-writes":
            return _concurrent_update_obligation(origin, steps, *cast.refusal)
        if cast.kind == "bijective":
            parts = _bijective_parts(origin, steps)
        else:
            parts = _monotone_parts(origin, steps, bindings)
    except Unstatable as exc:
        return _declined(str(exc))
    counterexample = None
    if cast.refusal is not None:
        counterexample = _refusal(origin, steps, cast.refusal, parts, bindings)
    return _obligation(parts, counterexample, refuted=cast.refuted)


def _monotone_parts(
    origin: Any, steps: Sequence[Any], bindings: _RefusalBindings,
) -> list[Any]:
    lanky = _lanky_obligations()
    term = origin._term
    parts = []
    assumed = steps[-1].assumptions if steps else ()
    work = steps[-1].work if steps else None
    private = {
        step.window.array
        for step in steps
        if step.window is not None and step.window.private
    }
    scratch = {
        step.window.array
        for step in steps
        if step.window is not None and step.window.scratchpad
    }
    for found in _cast_classes(origin, steps):
        claim = Claim(term)
        claim.hypotheses.extend(assumed)
        a, b = found.a, found.b
        chain_a = _chain(claim, origin, a, steps, "a")
        chain_b = _chain(claim, origin, b, steps, "b")
        if found.kind == "window":
            first, second = found.accesses
            at_a = _footprint_place(
                claim, a, list(chain_a[0].values()), first.inames, first.domain, "c"
            )
            at_b = _footprint_place(
                claim, b, list(chain_b[0].values()), second.inames, second.domain, "d"
            )
            bindings.extra[found.name] = (
                tuple(var.name for var in at_a[len(a.inames):]),
                tuple(var.name for var in at_b[len(b.inames):]),
            )
            placement = found.window.placement
            claim.hypotheses.append(
                _equal(
                    placement.at(
                        [_renamed(i, first.inames, at_a) for i in first.indices]
                    ),
                    placement.at(
                        [_renamed(i, second.inames, at_b) for i in second.indices]
                    ),
                )
            )
            stage = len(found.window.steps)
            claim.hypotheses.append(
                lexicographically_before(
                    _stage_time(origin, steps, stage, a.id, chain_a[stage]),
                    _stage_time(origin, steps, stage, b.id, chain_b[stage]),
                )
            )
        elif found.kind == "carried":
            producer, at, stored_first = found.through
            p = claim.coordinates(producer.inames, "p")
            bindings.extra[found.name] = (tuple(var.name for var in p),)
            domain = _described(
                producer.domain, f"the loops of {_said(term, producer.id)}"
            )
            claim.hypotheses.append(domain.predicate(p))
            at_p = dict(zip(producer.inames, p, strict=True))
            reader, chain_r = (a, chain_a) if stored_first else (b, chain_b)
            # the producer's instance stored the cell the reader reads
            claim.hypotheses.append(
                _equal(
                    [
                        _renamed(i, producer.inames, p)
                        for i in producer.assignee.indices
                    ],
                    [substitute(plain(i), dict(chain_r[0])) for i in at],
                )
            )
            claim.hypotheses.append(
                _same_cell(
                    origin,
                    a,
                    b,
                    found.first[2],
                    found.second[2],
                    chain_a[0],
                    chain_b[0],
                    found.first[1],
                )
            )
            source = origin._origin_layout.coords
            writer, chain_x = (b, chain_b) if stored_first else (a, chain_a)
            then = _time(source, origin._origin_order, {}, producer.id, at_p)
            other = _time(source, origin._origin_order, {}, writer.id, chain_x[0])
            claim.hypotheses.append(
                lexicographically_before(then, other)
                if stored_first
                else lexicographically_before(other, then)
            )
            if a.id == b.id:
                names = list(chain_a[0])
                claim.hypotheses.append(
                    LogicalNot(
                        _equal(
                            [chain_a[0][name] for name in names],
                            [chain_b[0][name] for name in names],
                        )
                    )
                )
        else:
            claim.hypotheses.append(
                _same_cell(
                    origin,
                    a,
                    b,
                    found.first[2],
                    found.second[2],
                    chain_a[0],
                    chain_b[0],
                    found.first[1],
                )
            )
            source = origin._origin_layout.coords
            claim.hypotheses.append(
                lexicographically_before(
                    _time(source, origin._origin_order, {}, a.id, chain_a[0]),
                    _time(source, origin._origin_order, {}, b.id, chain_b[0]),
                )
            )
        goal = lexicographically_before(
            _stage_time(origin, steps, len(steps), a.id, chain_a[-1]),
            _stage_time(origin, steps, len(steps), b.id, chain_b[-1]),
        )
        # Private instances on different owners do not share a slot. RAW
        # value flow still requires the reader to run on its producer's owner;
        # only storage conflicts (including WAR/WAW of the original cells)
        # are conditional on sharing. Match Schedule._per_work_item without
        # importing its computed relations into the independently stated claim.
        storage_conflict = (
            found.kind == "window"
            or not (found.first[0] == "write" and found.second[0] == "read")
        )
        cells = (found.first, found.second) if found.kind == "source" else None
        private_conflict = found.first[1] in private and storage_conflict
        group_conflict = found.first[1] in scratch and storage_conflict
        if work is not None and (private_conflict or group_conflict):
            claim.hypotheses.append(
                _work_item_goal(
                    claim,
                    work,
                    (a.id, found.first[3], chain_a[-1]),
                    (b.id, found.second[3], chain_b[-1]),
                    may_share=True,
                    groups_only=group_conflict,
                    cells=cells,
                )
            )
        parts.append(lanky.Part(found.name, found.label, claim.close(goal)))
        if work is not None and not private_conflict:
            name = f"{found.name}_work_item"
            bindings.work[name] = {}
            # A separate local-barriers prerequisite checks the launch.
            exchanged = steps[-1].exchange
            if isinstance(exchanged, str):
                exchanged = (exchanged,)
            exchange = (
                bool(exchanged)
                and found.first[1] in exchanged
                and a.id != b.id
            )
            together = _work_item_goal(
                claim,
                work,
                (a.id, found.first[3], chain_a[-1]),
                (b.id, found.second[3], chain_b[-1]),
                groups_only=exchange,
                bound_parameters=bindings.work[name],
                cells=cells,
                body_values=bindings.body_values.setdefault(name, {}),
            )
            parts.append(
                lanky.Part(
                    name,
                    f"{found.label}, on one work group" if exchange
                    else f"{found.label}, on one work item",
                    claim.close(together),
                )
            )
    if work is not None:
        parts += _within_parts(origin, steps, work, bindings)
    if not parts:
        # no two accesses a dependence can join: there is nothing to reverse
        parts.append(
            lanky.Part(
                "no_dependence",
                f"{term.name} has no two accesses a dependence can join",
                Claim(term).close(True),
            )
        )
    return parts


def _work_item_goal(
    claim: Claim,
    work: Any,
    one: tuple[str, str, Mapping[str, Any]],
    other: tuple[str, str, Mapping[str, Any]],
    *,
    may_share: bool = False,
    groups_only: bool = False,
    bound_parameters: dict[str, str] | None = None,
    cells: tuple[tuple, tuple] | None = None,
    body_values: dict[str, int] | None = None,
) -> Any:
    """Two instances run on one work item of every hardware axis, as a proposition."""
    starts: dict[str, Any] = {}
    results: dict[str, Any] = {}

    def start(loop: str) -> Any:
        if loop not in starts:
            known = work.starts.get(loop)
            if known is None:
                starts[loop] = claim.fresh(f"start_{loop}")
                if bound_parameters is not None:
                    bound_parameters[starts[loop].name] = work.start_parameters[loop]
            else:
                starts[loop] = plain(known)
        return starts[loop]

    def at(end: tuple[str, str, Mapping[str, Any]], axis: str, side: int) -> Any:
        stmt_id, part, values = end
        loop = work.loops[stmt_id].get(axis)
        if loop is not None:
            begins = start(loop)
            if isinstance(begins, int) and not isinstance(begins, bool) and not begins:
                # loopy counts the work items from 0, as it mostly does
                return values[loop]
            return values[loop] - begins
        if part == "sum" and cells is not None:
            read, write = cells[side], cells[1 - side]
            if write[0] == "write" and write[3] == "" and read[1] == write[1]:
                item = work.body_item(
                    axis, read[1], stmt_id, read[2], (other, one)[side][0], write[2]
                )
                if item is not None:
                    binding = work.endpoints.body_axes[stmt_id, read[1], axis]
                    k = claim.fresh(f"{binding.loop}_read")
                    # The source read and write select the same cell. Retain
                    # that *source* index equation in the theorem over k.
                    index = plain(read[2][binding.component])
                    at_read = substitute(index, {binding.loop: k})
                    at_write = plain(write[2][binding.component])
                    claim.hypotheses.append(Comparison(at_read, "==", at_write))
                    if body_values is not None:
                        body_values[k.name] = int(at_write)
                    return k - binding.base
                return None
        if part == "" and axis in work.summed[stmt_id]:
            if (stmt_id, axis) in work.result_items:
                return work.result_items[stmt_id, axis]
            if axis not in results:
                name = "".join(c if c.isalnum() else "_" for c in axis)
                results[axis] = claim.fresh(f"result_{name}")
                if bound_parameters is not None:
                    bound_parameters[results[axis].name] = work.result_parameters[axis]
            return results[axis]
        return None

    equal = []
    for axis in work.axes:
        if groups_only and not axis.startswith("g."):
            continue
        first, second = at(one, axis, 0), at(other, axis, 1)
        if first is None or second is None:
            if may_share:
                # An access on every item intersects the other access's
                # owners. It does not, however, establish RAW owner equality.
                continue
            return False
        equal.append(Comparison(first, "==", second))
    return conjunction(equal)


def _within_parts(
    origin: Any, steps: Sequence[Any], work: Any, bindings: _RefusalBindings
) -> list[Any]:
    """A statement's sum reading a cell its own instruction writes, apart."""
    lanky = _lanky_obligations()
    schedule = _schedule_module()
    term = origin._term
    # the zeros no read sees are gone before any step (Schedule._gone)
    gone: set[str] = set(origin._gone)
    for step in steps:
        gone |= set(step.gone)
    # (statement, the cell its sum reads, its instruction's write)
    pairs: list[tuple[Stmt, tuple, tuple]] = []
    for stmt in term.stmts:
        if stmt.id in gone:
            continue
        accesses = schedule._accesses(stmt, term)
        for read in accesses:
            if read[0] != "read" or read[3] != "sum":
                continue
            for write in accesses:
                if write[0] == "write" and write[3] == "" and write[1] == read[1]:
                    pairs.append((stmt, tuple(read[2]), write))
    for step in steps:
        if step.substituted is None:
            continue
        array, producer, readers = step.substituted
        stored = producer.assignee.indices
        reads = [
            (name, indices)
            for kind, name, indices, _part in schedule._accesses(producer, term)
            if kind == "read"
        ]
        for reader in readers:
            if reader.id in gone:
                continue
            accesses = schedule._accesses(reader, term)
            for kind, name, at, part in accesses:
                if kind != "read" or name != array or part != "sum":
                    continue
                renaming = {
                    index.name: plain(value)
                    for index, value in zip(stored, at, strict=True)
                }
                for read, indices in reads:
                    moved = tuple(substitute(plain(i), renaming) for i in indices)
                    for write in accesses:
                        if write[0] == "write" and write[3] == "" and write[1] == read:
                            pairs.append((reader, moved, write))
    assumed = steps[-1].assumptions
    parts = []
    for count, (stmt, cell, write) in enumerate(
        pair for pair in pairs if len(pair[1]) == len(pair[2][2])
    ):
        loops = work.loops[stmt.id]
        apart = [axis for axis in work.axes if loops.get(axis) is None]
        if not apart:
            continue
        claim = Claim(term)
        claim.hypotheses.extend(assumed)
        chain = _chain(claim, origin, stmt, steps, "a")
        same = _same_cell(
            origin, stmt, stmt, cell, write[2], chain[0], chain[0], write[1]
        )
        claim.hypotheses.append(same)
        written = _cell(term, stmt, write[1], write[2])
        name = f"within_{count}"
        bindings.within[name] = (stmt, cell, write)
        goal = _work_item_goal(
            claim, work, (stmt.id, "sum", chain[-1]), (stmt.id, "", chain[-1]),
            cells=(("read", write[1], cell, "sum"), write),
            body_values=bindings.body_values.setdefault(name, {}),
        )
        parts.append(
            lanky.Part(
                f"within_{count}",
                f"the sum of {_said(term, stmt.id)} reads {written}, which its "
                "instruction "
                f"writes, on another work item of {', '.join(apart)}",
                claim.close(goal),
            )
        )
    return parts


def plain(expr: Any) -> Any:
    """``expr`` with the casts of the trace taken off, as native Lanky TermIR."""
    from loopty.ir.expr import loopty_from_pymbolic

    return loopty_from_pymbolic(_schedule_module()._plain(expr))


def _stage_time(
    origin: Any, steps: Sequence[Any], stage: int, stmt_id: str, values: Any
) -> list[Any]:
    """A statement's time vector after the first ``stage`` steps."""
    if stage == 0:
        return _time(
            origin._origin_layout.coords, origin._origin_order, {}, stmt_id, values
        )
    step = steps[stage - 1]
    return _time(step.new, step.order, step.tags, stmt_id, values, step.unordered)


@dataclass(frozen=True)
class _Class:
    """One dependence class of a cast, as the steps before it leave the term."""

    name: str
    label: str
    a: Stmt
    b: Stmt
    first: tuple
    second: tuple
    kind: str = "source"
    window: Any = None
    accesses: tuple = ()
    through: Any = None


def _cast_classes(origin: Any, steps: Sequence[Any]) -> list[_Class]:
    """Every dependence class a cast after ``steps`` is checked on."""
    from loopty.verify import window as win

    schedule = _schedule_module()
    term = origin._term
    # the zeros no read sees are gone before any step (Schedule._gone)
    gone: set[str] = set(origin._gone)
    for step in steps:
        gone |= set(step.gone)
    out: list[_Class] = []
    for n, (a, b, first, second) in enumerate(_classes(origin)):
        if a.id in gone or b.id in gone:
            continue
        out.append(
            _Class(
                f"dependence_{n}",
                _class_label(origin._term, a, b, first, second),
                a,
                b,
                first,
                second,
            )
        )
    count = 0
    for step in steps:
        if step.substituted is None:
            continue
        array, producer, readers = step.substituted
        stored = producer.assignee.indices
        # each read once: u[j] * u[j] reads one cell
        reads = list(
            {
                (access[1], tuple(render(i) for i in access[2])): access
                for access in schedule._accesses(producer, term)
                if access[0] == "read"
            }.values()
        )
        writes = [
            (stmt, access)
            for stmt in term.stmts
            if stmt.id not in gone
            for access in schedule._accesses(stmt, term)
            if access[0] == "write"
        ]
        for reader in readers:
            if reader.id in gone:
                continue
            for kind, name, at, part in schedule._accesses(reader, term):
                if kind != "read" or name != array:
                    continue
                renaming = {
                    index.name: plain(value)
                    for index, value in zip(stored, at, strict=True)
                }
                for _kind, read, indices, _part in reads:
                    moved = tuple(substitute(plain(i), renaming) for i in indices)
                    mine = ("read", read, moved, part)
                    for writer, access in writes:
                        if access[1] != read or len(access[2]) != len(moved):
                            continue
                        for stored_first in (True, False):
                            pair = (
                                (reader, writer, mine, access)
                                if stored_first
                                else (writer, reader, access, mine)
                            )
                            a, b, first, second = pair
                            out.append(
                                _Class(
                                    f"carried_{count}",
                                    _class_label(origin._term, a, b, first, second)
                                    + f", through {_said(origin._term, producer.id)}",
                                    a,
                                    b,
                                    first,
                                    second,
                                    kind="carried",
                                    through=(producer, tuple(at), stored_first),
                                )
                            )
                            count += 1
    count = 0
    for step in steps:
        window = step.window
        if window is None:
            continue
        found = win.window_accesses(term, window)
        for one in found:
            for other in found:
                if one.kind == "read" and other.kind == "read":
                    continue
                first = (one.kind, window.array, one.indices, one.part)
                second = (other.kind, window.array, other.indices, other.part)
                out.append(
                    _Class(
                        f"window_{count}",
                        _class_label(origin._term, one.stmt, other.stmt, first, second)
                        + f", one slot of {window.placement}",
                        one.stmt,
                        other.stmt,
                        first,
                        second,
                        kind="window",
                        window=window,
                        accesses=(one, other),
                    )
                )
                count += 1
    return out


def _bijective_parts(origin: Any, steps: Sequence[Any]) -> list[Any]:
    lanky = _lanky_obligations()
    term = origin._term
    step = steps[-1]
    earlier = steps[:-1]
    assumed = step.assumptions
    gone: set[str] = set(origin._gone)
    for earlier_step in steps:
        gone |= set(earlier_step.gone)
    parts = []
    for stmt in term.stmts:
        if stmt.id not in step.isl_maps or stmt.id in gone:
            continue
        old = step.old[stmt.id]
        new = step.new[stmt.id]
        mapping = step.isl_maps[stmt.id]
        inputs = tuple(mapping.get_var_names(isl.dim_type.in_))

        # every instance has an image, isl's functional form the witness
        claim = Claim(term)
        claim.hypotheses.extend(assumed)
        before = _chain(claim, origin, stmt, earlier, "a")[-1]
        images = claim.fresh_all(new, "image")
        relation = _relation(step, stmt.id, before, images, term)
        params = {name: Var(name) for name in mapping.get_var_names(isl.dim_type.param)}
        form = _functional_form(mapping, [before[name] for name in inputs], params)
        witness = []
        if form is not None:
            names = mapping.get_var_names(isl.dim_type.out)
            for condition, found in form:
                outputs = dict(zip(names, found, strict=True))
                values = tuple(outputs.get(name, before.get(name)) for name in new)
                witness.append(lanky.Piece(values, condition))
        from lanky.terms import Exists

        goal = Exists(tuple((images[name], Int) for name in new), relation)
        hints = lanky.Hints(witness=tuple(witness)) if witness else lanky.Hints()
        parts.append(
            lanky.Part(
                f"{stmt.id}_total",
                f"every instance of {_said(term, stmt.id)} has an image",
                claim.close(goal),
                hints,
            )
        )

        # one image only
        claim = Claim(term)
        claim.hypotheses.extend(assumed)
        before = _chain(claim, origin, stmt, earlier, "a")[-1]
        first = dict(zip(new, claim.coordinates(new, "c"), strict=True))
        second = dict(zip(new, claim.coordinates(new, "d"), strict=True))
        claim.hypotheses.append(_relation(step, stmt.id, before, first, term))
        claim.hypotheses.append(_relation(step, stmt.id, before, second, term))
        goal = _equal([first[n] for n in new], [second[n] for n in new])
        parts.append(
            lanky.Part(
                f"{stmt.id}_single_valued",
                f"no instance of {_said(term, stmt.id)} has two images",
                claim.close(goal),
            )
        )

        # no two instances share an image
        claim = Claim(term)
        claim.hypotheses.extend(assumed)
        one = _chain(claim, origin, stmt, earlier, "a")[-1]
        other = _chain(claim, origin, stmt, earlier, "b")[-1]
        image = dict(zip(new, claim.coordinates(new, "c"), strict=True))
        claim.hypotheses.append(_relation(step, stmt.id, one, image, term))
        claim.hypotheses.append(_relation(step, stmt.id, other, image, term))
        goal = _equal([one[n] for n in old], [other[n] for n in old])
        parts.append(
            lanky.Part(
                f"{stmt.id}_injective",
                f"no two instances of {_said(term, stmt.id)} share an image",
                claim.close(goal),
            )
        )
    if not parts:
        # a step that moves no statement renames nothing, which is one for one
        claim = Claim(term)
        parts.append(
            lanky.Part(
                "identity",
                f"{step.text} moves no instance",
                claim.close(True),
            )
        )
    return parts


def _access_at(
    inames: Sequence[str], domain: isl.Set, indices: Sequence[Any],
    coords: Mapping[str, int], params: Mapping[str, int],
) -> isl.Map:
    """The exact access at the supplied loops, with sum binders still free."""
    from loopty.verify.window import affine_indices

    if not affine_indices(indices):
        raise Unstatable("an indirect access has no exact witness map")
    relation = flow.access_relation(inames, domain, indices)
    relation = _schedule_module()._at_sizes(relation, params)
    for i, name in enumerate(inames):
        if name in coords:
            relation = relation.fix_val(isl.dim_type.in_, i, int(coords[name]))
    return relation


def _shared_access(
    first: isl.Map, second: isl.Map, placement: Any = None,
) -> Any:
    """Concrete loops reaching the same cell, or the same slot when requested."""
    from loopty.verify.oracle import sample_pair
    from loopty.verify.window import _aligned

    if placement is not None:
        slot = placement.isl_map()
        first = first.apply_range(slot)
        second = second.apply_range(slot)
    first, second = _aligned(first, second)
    return sample_pair(first.apply_range(second.reverse()))


def _carried_point(
    origin: Any, found: _Class, source: Mapping[str, int], sink: Mapping[str, int],
    params: Mapping[str, int], binders: Sequence[str],
) -> dict[str, int] | None:
    """A producer that supplied the read and has the dependence's original order."""
    from lanky.terms import structurally_equal

    from loopty.verify.window import accesses, lift

    producer, requested, stored_first = found.through
    reader, read_at = (found.a, source) if stored_first else (found.b, sink)
    writer, wrote_at = (found.b, sink) if stored_first else (found.a, source)
    layout = origin._origin_layout
    ordered = origin._before if stored_first else origin._before.reverse()
    ordered = _schedule_module()._at_sizes(ordered, params)
    ordered = ordered.fix_val(isl.dim_type.out, 0, layout.index(writer.id))
    for k, name in enumerate(writer.inames, start=1):
        ordered = ordered.fix_val(isl.dim_type.out, k, wrote_at[name])
    allowed = ordered.domain().apply(
        lift(producer, layout.index(producer.id), layout.width)
    )
    writing = _access_at(
        producer.inames, producer.domain, producer.assignee.indices, {}, params
    )
    writing = writing.intersect_domain(allowed)
    for access in accesses(origin._term, producer.assignee.array, (reader,)):
        if access.kind != "read" or not structurally_equal(access.indices, requested):
            continue
        reading = _access_at(access.inames, access.domain, requested, read_at, params)
        pair = _shared_access(reading, writing)
        if pair is not None:
            taken, stored = pair
            values = _point(binders, stored)
            # The original read spelling in the carried premise retains its
            # enclosing sum binders. The statement's own loops have stage names.
            own = len(reader.inames)
            values.update(_point(access.inames[own:], taken[own:]))
            return values
    return None


def _window_pair_point(
    found: _Class, source: Mapping[str, int], sink: Mapping[str, int],
    params: Mapping[str, int], names: tuple[tuple[str, ...], ...],
) -> dict[str, int] | None:
    """Reduction coordinates on each end of a cast that reordered one slot."""
    a, b = found.accesses
    left = _access_at(a.inames, a.domain, a.indices, source, params)
    right = _access_at(b.inames, b.domain, b.indices, sink, params)
    pair = _shared_access(left, right, found.window.placement)
    if pair is None:
        return None
    x, y = pair
    return {
        **_point(names[0], x[len(a.stmt.inames):]),
        **_point(names[1], y[len(b.stmt.inames):]),
    }


def _refusal(
    origin: Any, steps: Sequence[Any], refusal: Any, parts: Sequence[Any],
    bindings: _RefusalBindings,
) -> Any:
    """The refused class and isl's pair, as a counterexample to its part."""
    from lanky.terms import structurally_equal

    crossing = isinstance(refusal, _schedule_module()._WorkItemRefusal)
    dep, witness = (refusal.dependence, refusal.witness) if crossing else refusal
    if not witness:
        return None
    (source_id, source), (sink_id, sink), params = witness
    kinds = {
        "raw": ("write", "read"),
        "war": ("read", "write"),
        "waw": ("write", "write"),
    }
    wanted = kinds.get(dep.kind)
    text = _pair_text(origin, (source_id, source), (sink_id, sink), params)
    if crossing:
        one, other = refusal.items
        text += f", on work items {one} and {other} of {refusal.axis}"
    if crossing and dep.within_read is not None:
        for name, (stmt, cell, write) in bindings.within.items():
            if (
                stmt.id != source_id or stmt.id != sink_id or source != sink
                or write[1] != dep.array
                or not structurally_equal(cell, dep.within_read)
                or not structurally_equal(write[2], dep.sink_indices)
            ):
                continue
            part = next(p for p in parts if p.name == name)
            try:
                values = dict(params)
                values.update(_stages(origin, stmt, steps, source, params, "a", part))
            except (Unstatable, isl.Error, KeyError, ValueError):
                return None
            values.update(bindings.body_values.get(name, {}))
            return _counterexample(part, values, text)
        return None
    for found in _cast_classes(origin, steps):
        a, b, first, second = found.a, found.b, found.first, found.second
        if (found.kind == "window") != (getattr(dep, "window", None) is not None):
            continue
        if (found.kind == "carried") != bool(dep.through):
            continue
        if found.kind == "carried" and found.through[0].assignee.array != dep.through:
            continue
        if (a.id, b.id) != (dep.source, dep.sink) or (first[0], second[0]) != wanted:
            continue
        if crossing and (first[3], second[3]) != (dep.source_part, dep.sink_part):
            continue
        from loopty.ir.expr import loopty_from_pymbolic

        if (
            first[1] != dep.array
            or not structurally_equal(
                tuple(loopty_from_pymbolic(e) for e in first[2]),
                tuple(loopty_from_pymbolic(e) for e in dep.source_indices),
            )
            or not structurally_equal(
                tuple(loopty_from_pymbolic(e) for e in second[2]),
                tuple(loopty_from_pymbolic(e) for e in dep.sink_indices),
            )
        ):
            continue
        name = f"{found.name}_work_item" if crossing else found.name
        part = next((p for p in parts if p.name == name), None)
        if part is None:
            return None
        try:
            values = dict(params)
            for stmt, coords, tag in ((a, source, "a"), (b, sink, "b")):
                values |= _stages(origin, stmt, steps, coords, params, tag, part)
            extra = {}
            if found.kind == "carried":
                extra = _carried_point(
                    origin, found, source, sink, params, bindings.extra[found.name][0]
                )
            elif found.kind == "window" and "sum" in (first[3], second[3]):
                extra = _window_pair_point(
                    found, source, sink, params, bindings.extra[found.name]
                )
            if extra is None:
                continue
            values.update(extra)
        except (Unstatable, isl.Error, KeyError, ValueError):
            return None
        if crossing:
            values.update(bindings.body_values.get(name, {}))
            values |= {
                binder: refusal.hidden[parameter]
                for binder, parameter in bindings.work[name].items()
                if parameter in refusal.hidden
            }
        return _counterexample(part, values, text)
    return None


def _pair_text(
    origin: Any,
    source: tuple[str, Mapping[str, int]],
    sink: tuple[str, Mapping[str, int]],
    params: Mapping[str, int],
) -> str:
    """``u[t + 1, i] = ... (f.py:3) at t=0, i=8 and the same statement at t=1,
    i=7, where nt=16``: a refused pair, as the refusal names it."""
    from loopty.ir.source import instances_text

    named = getattr(origin, "_named", None)
    if callable(named):
        first, second = named(source, sink)
    else:
        first, second = instances_text(
            {stmt.id: stmt for stmt in origin._term.stmts}, source, sink
        )
    sizes = ", ".join(f"{k}={v}" for k, v in params.items())
    return f"{first} and {second}" + (f", where {sizes}" if sizes else "")


def _stages(
    origin: Any,
    stmt: Stmt,
    steps: Sequence[Any],
    coords: Mapping[str, int],
    params: Mapping[str, int],
    tag: str,
    part: Any,
) -> dict[str, int]:
    """Every coordinate of one instance at every stage, by its name in ``part``."""
    binders = {var.name for var, _ in part.term.binders}

    def named(loop: str, suffix: str) -> str:
        name = f"{loop}_{suffix}"
        while name not in binders and name + "_" in binders:
            name += "_"
        return name

    out: dict[str, int] = {}
    current = dict(coords)
    for loop, value in current.items():
        out[named(loop, tag)] = int(value)
    for k, step in enumerate(steps, start=1):
        after: dict[str, int] = {}
        mapping = step.isl_maps.get(stmt.id)
        if mapping is not None:
            inputs = mapping.get_var_names(isl.dim_type.in_)
            outputs = mapping.get_var_names(isl.dim_type.out)
            fixed = mapping
            names = fixed.get_var_names(isl.dim_type.param)
            for name, value in params.items():
                if name in names:
                    fixed = fixed.fix_val(
                        isl.dim_type.param,
                        names.index(name),
                        isl.Val.int_from_si(fixed.get_ctx(), int(value)),
                    )
            for position, name in enumerate(inputs):
                fixed = fixed.fix_val(
                    isl.dim_type.in_,
                    position,
                    isl.Val.int_from_si(fixed.get_ctx(), int(current[name])),
                )
            point = fixed.range().sample_point()
            for position, name in enumerate(outputs):
                value = point.get_coordinate_val(isl.dim_type.set, position)
                after[name] = value.to_python()
        for name in step.old[stmt.id]:
            if name not in after and name in current:
                after[name] = current[name]
        current = {name: after[name] for name in step.new[stmt.id]}
        for loop, value in current.items():
            out[named(loop, f"{tag}{k}")] = int(value)
    return out
