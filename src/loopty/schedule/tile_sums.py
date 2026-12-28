"""Tiles whose sums stay in registers: ``Schedule.tile_sums``.

``tile_sums(k.i, 8)`` runs eight iterations of a loop side by side, inside the
loops of the sums each iteration has. It is a composition: every step here is a method
of :class:`~loopty.schedule.Schedule`, with the check that method makes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from loopty.ir.handles import Array, Statement
from loopty.ir.term import _expr_var_names, bounds_need, plain_sums
from loopty.schedule.buildable import _full_simd_lanes

if TYPE_CHECKING:
    from loopty.schedule.schedule import Schedule
from loopty.ir.expr import VAR_TYPES


def tile_sums(schedule: Schedule, loop: Any, width: int, text: str) -> Schedule:
    """``schedule`` with ``width`` iterations of ``loop`` side by side in its sums."""
    name = schedule._loop(loop, text)
    if name not in schedule._order:
        raise ValueError(
            f"{text}: {loop!r} is the loop of a sum. Name the loop of the statement "
            "around it, whose iterations each have a sum of their own"
        )
    schedule._term_step_refused(text, "tile_sums")
    term = schedule._term
    #: How many loops each statement has around the tiled one.
    around = {
        stmt.id: stmt.inames.index(name) for stmt in term.stmts if name in stmt.inames
    }
    sums = [
        stmt.id for stmt in term.stmts if stmt.id in around
        for _ in plain_sums(stmt.expr)
    ]
    if not sums:
        raise ValueError(
            f"{text}: no statement in {loop!r} has a reduce_sum(...) that is always "
            f"computed. Without one, write vectorize({loop!r}, {width})"
        )

    # Each sum in an array of its own, with the loop innermost.
    own = dict(around)
    #: The statement of the source each new statement was made from.
    came: dict[str, str] = {}
    kept = []
    for stmt_id in sums:
        stmt = schedule._term.stmt(stmt_id)
        target = stmt.assignee
        axes = [i for i, x in enumerate(target.indices) if name in _expr_var_names(x)]
        if len(axes) != 1:
            raise ValueError(
                f"{text}: {schedule._stmt_shown(stmt_id)} names {loop!r} in "
                f"{len(axes)} of the indices it stores at. A tile needs exactly one, "
                "which says whose sum it is"
            )
        if bounds_need(schedule._term, plain_sums(stmt.expr)[0], name):
            raise ValueError(
                f"{text}: the sum of {schedule._stmt_shown(stmt_id)} has other terms "
                f"for each {loop!r}, so iterations of it cannot share the loops of the "
                "sum. Name a loop whose iterations sum over the same rows, such as the "
                "loop over the targets of one box"
            )
        into = schedule._fresh_cache_name(f"{target.array}_sum")
        handle = Statement(
            Array(schedule._handles, (), target.array, target.array), stmt, 0
        )
        schedule = schedule.expand_reduction(handle, over=loop, into=into)
        for made in schedule._term.stmts:
            if made.assignee.array == into:
                around[made.id] = around[stmt_id]
                own[made.id] = len(made.inames) - 1
                came[made.id] = stmt_id
        kept.append((into, _lane_of(target.indices, axes[0], width)))

    # Each statement's loop in tiles, the lanes innermost, and one loop over tiles.
    nests = {
        stmt.id: stmt.inames for stmt in schedule._term.stmts if stmt.id in around
    }
    tiled = {
        nest[own[stmt_id]]: schedule._handle_of(nest[own[stmt_id]])
        for stmt_id, nest in nests.items()
    }
    named = {
        inner: schedule._handle_of(inner)
        for nest in nests.values() for inner in nest if inner not in tiled
    }
    within = {
        stmt_id: [named[x] for x in nest if x in named][around[stmt_id]:]
        for stmt_id, nest in nests.items()
    }
    # Two statements in one tiled loop share its lanes, so they share the loops around
    # the lanes as well: with other loops there, no nest holds both.
    first: dict[str, str] = {}
    for stmt_id, nest in nests.items():
        other = first.setdefault(nest[own[stmt_id]], stmt_id)
        if [*map(repr, within[other])] != [*map(repr, within[stmt_id])]:
            lone, deep = sorted((other, stmt_id), key=lambda x: len(within[x]))
            raise ValueError(
                f"{text}: {schedule._stmt_shown(lone)} and "
                f"{schedule._stmt_shown(deep)} share {loop!r}, but not the loops "
                f"inside it, which go around the {width} lanes. Write "
                f"{schedule._stmt_shown(lone)} in a loop of its own, before or after"
            )
    inside = dict.fromkeys(loop for loops in within.values() for loop in loops)
    # The loops of the source inside the tiled one: each statement has its own now.
    shared: dict[str, dict[Any, None]] = {}
    for stmt_id in nests:
        nest = term.stmt(came.get(stmt_id, stmt_id)).inames
        for loop_name, now in zip(
            nest[around[stmt_id] + 1:], within[stmt_id], strict=False
        ):
            shared.setdefault(loop_name, {})[now] = None
    if shared:
        schedule = schedule.interchange(*inside, *tiled.values())
        for now in shared.values():
            if len(now) > 1:
                schedule = schedule.fuse(*now)
    for handle in tiled.values():
        schedule = schedule.split(handle, width)
    schedule = schedule.interchange(
        *(handle.outer for handle in tiled.values()),
        *{schedule._loop(now, text): now for now in inside}.values(),
        *(handle.inner for handle in tiled.values()),
    )
    if len(tiled) > 1:
        schedule = schedule.fuse(*(handle.outer for handle in tiled.values()))

    # The sums of one tile are live at once: one register for each lane.
    for into, lane in kept:
        array = Array(schedule._handles, (), into, into)
        schedule = schedule.contract(array, lane, memory="private")
    for handle in tiled.values():
        schedule = schedule.simd(handle.inner)
    if schedule._kernel is None or all(
        _full_simd_lanes(
            schedule._kernel.default_entrypoint, schedule._loop(h.inner, text), width
        )
        for h in tiled.values()
    ):
        return schedule  # a whole number of tiles, or no code at all
    return schedule._last_tile_apart(next(iter(tiled.values())).outer)


def _lane_of(indices: tuple[Any, ...], axis: int, width: int) -> Any:
    """``lambda t, i: i % 8``: the register of a cell, by the index of its lane."""
    from loopty.verify.window import Placement

    names = tuple(
        x.name if isinstance(x, VAR_TYPES) else f"i{at}"
        for at, x in enumerate(indices)
    )
    if len(set(names)) < len(names):
        names = tuple(f"i{at}" for at in range(len(names)))
    from lanky.ir import Var

    return Placement(names, (Var(names[axis]) % width,))
