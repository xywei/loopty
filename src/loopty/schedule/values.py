"""Separate true value dependences from storage-reuse dependences (#828).

A kernel as written fixes which store each read sees. From that follow two
different kinds of ordering constraints:

- **value dependences** (minimal order): each read after the store (or commuting
  updates) whose value it actually reads, computed on the original kernel as
  written (never after a loop step, avoiding #829);
- **storage-reuse dependences**: anti-dependences (WAR) and output dependences
  (WAW) that arise solely from reusing the same array/cell for distinct values.

This module provides:
- :func:`value_dependences` and :func:`storage_dependences` over a :class:`Nest`;
- :func:`minimal_order` (exposed as :meth:`Schedule.minimal_order`) to inspect
  the minimal order, storage-only constraints, and free loops in plain words;
- :func:`storage_refusal_hint` to report when a refused step is blocked solely
  by storage reuse, together with the ``sched.rename(...)`` fix and memory cost;
- :func:`rename_schedule` (exposed as :meth:`Schedule.rename`), a checked term
  rewrite that gives reused scratch arrays — or an output parameter's earlier
  values that are only used inside — their own storage, verified by ISL via
  :func:`loopty.schedule.rewrites.rewritten`.

Heavy imports stay lazy to preserve Loopty's fast startup boundary.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from lanky.ir import Subscript as _lanky_Subscript
from lanky.ir import Var as _lanky_Var

if TYPE_CHECKING:
    import islpy as isl

    from loopty.ir.term import ArrType, Stmt, Term
    from loopty.schedule import Schedule
    from loopty.schedule.dependences import _Dep
    from loopty.schedule.nest import Nest

__all__ = [
    "MinimalOrder",
    "OrderEdge",
    "memory_cost_text",
    "minimal_order",
    "rename_schedule",
    "storage_dependences",
    "storage_refusal_hint",
    "value_dependences",
]


# {{{ Value vs storage-reuse dependences on the original Nest


def _stores_by_kind(
    nest: Nest,
    array: str,
    *,
    commuting: bool,
    commuting_with: str | None = None,
) -> isl.Map | None:
    """Instances storing into ``array`` (commuting updates or overwrites) -> cells."""
    from loopty.ir.flow import access_relation, independent_fibers
    from loopty.ir.term import commuting_op
    from loopty.schedule.dependences import _scoped_indices, _union

    term = nest.term

    def _matches(stmt: Stmt) -> bool:
        op = commuting_op(stmt, term)
        is_comm = (
            op == commuting_with
            if commuting_with is not None
            else op is not None
        )
        return is_comm == commuting

    return _union(
        nest.embed(stmt.id)
        .reverse()
        .apply_range(
            access_relation(
                stmt.inames,
                independent_fibers(term, nest.domains[stmt.id]),
                _scoped_indices(term, array, stmt.assignee.indices),
            )
        )
        for stmt in term.stmts
        if stmt.assignee.array == array
        and stmt.kind != "evaluate"
        and _matches(stmt)
    )


def _value_sources(nest: Nest, stmt: Stmt, access: tuple) -> isl.Map | None:
    """For one read ``access`` of ``stmt``, the store instance(s) whose value it sees.

    Returns an ``isl.Map`` from the read-point space (``access[3]``) to the
    uniform instance space of ``nest``, or ``None`` if no store precedes the read.

    - Non-commuting overwrites take the exact last store before the read
      (``lexmax`` of ``nest.time`` when affine; all prior stores when non-affine).
    - Commuting updates (``y[i] += ...``) after the last overwrite all contribute
      to the value read by a normal reader, while a commuting update's own ``acc``
      read depends only on prior non-commuting stores (including updates using a
      different operator) and never on sibling updates using the same operator.
    """
    import islpy as isl

    from loopty.ir.flow import access_relation, independent_fibers
    from loopty.ir.term import commuting_op
    from loopty.schedule.dependences import _scoped_indices

    array, indices, kind, inames, domain = access
    if kind == "write":
        return None
    term = nest.term
    my_op = commuting_op(stmt, term) if kind == "acc" else None
    at = nest._instance_of(stmt, inames, domain)
    read_acc = access_relation(
        inames,
        independent_fibers(term, domain),
        _scoped_indices(term, array, indices),
    )
    overwrites = _stores_by_kind(
        nest, array, commuting=False, commuting_with=my_op
    )
    comm_updates = _stores_by_kind(
        nest, array, commuting=True, commuting_with=my_op
    )
    if overwrites is None and comm_updates is None:
        return None

    all_told = nest._told(indices) and all(
        nest._told(other.assignee.indices)
        for other in term.stmts
        if other.assignee.array == array and other.kind != "evaluate"
    )

    last_overwrite: isl.Map | None = None
    if overwrites is not None:
        ow_writers = read_acc.apply_range(overwrites.reverse())
        ow_before = ow_writers.intersect(at.apply_range(nest.before.reverse()))
        if not ow_before.is_empty():
            if not all_told:
                last_overwrite = ow_before.coalesce()
            else:
                last_overwrite = (
                    ow_before.apply_range(nest.time)
                    .lexmax()
                    .apply_range(nest.time.reverse())
                    .intersect_range(nest.instances)
                    .coalesce()
                )

    # A commuting update's own acc-read only depends on the last non-commuting
    # store before it (including updates with a different operator), never on
    # sibling commuting updates with the same operator (which may reorder).
    if my_op is not None:
        return last_overwrite

    if comm_updates is None:
        return last_overwrite

    cu_writers = read_acc.apply_range(comm_updates.reverse())
    cu_before = cu_writers.intersect(at.apply_range(nest.before.reverse()))
    if cu_before.is_empty():
        return last_overwrite

    if last_overwrite is not None and all_told:
        ident = isl.Map.identity(nest.instances.get_space().map_from_set())
        stale = last_overwrite.apply_range(nest.before.reverse().union(ident))
        fresh = cu_before.subtract(stale).coalesce()
        if fresh.is_empty():
            return last_overwrite
        direct = last_overwrite.subtract_domain(fresh.domain()).coalesce()
        if direct.is_empty():
            return fresh
        return fresh.union(direct).coalesce()

    if last_overwrite is None:
        return cu_before.coalesce()
    return cu_before.union(last_overwrite).coalesce()


def value_dependences(nest: Nest) -> tuple[_Dep, ...]:
    """The minimal value-flow dependences of ``nest`` (each read after its store).

    Always computed on ``nest.term`` as written, before any loop transform.
    """
    import islpy as isl

    from loopty.ir.flow import statement_accesses
    from loopty.schedule.dependences import _Dep

    term = nest.term
    layout = nest.layout
    writers_by_id = {stmt.id: stmt for stmt in term.stmts}
    out: list[_Dep] = []

    for stmt in term.stmts:
        own = len(stmt.inames)
        for access in statement_accesses(stmt, term):
            array, indices, kind, inames, domain = access
            if kind == "write":
                continue
            sources = _value_sources(nest, stmt, access)
            if sources is None or sources.is_empty():
                continue
            within = nest._instance_of(stmt, inames, domain)
            # flow: reader_instance -> writer_instance; reverse for writer -> reader
            rel = within.reverse().apply_range(sources).reverse().coalesce()
            if rel.is_empty():
                continue
            sink_part = (
                "" if len(inames) == own else "sum" if len(inames) > own else "row"
            )
            idx_tuple = tuple(indices)
            for w_idx, w_id in enumerate(layout.stmt_ids):
                w_stmt = writers_by_id[w_id]
                if w_stmt.assignee.array != array:
                    continue
                piece = rel.fix_val(isl.dim_type.in_, 0, w_idx).coalesce()
                if piece.is_empty():
                    continue
                out.append(
                    _Dep(
                        kind="raw",
                        array=array,
                        source=w_id,
                        sink=stmt.id,
                        source_indices=tuple(w_stmt.assignee.indices),
                        sink_indices=idx_tuple,
                        relation=piece,
                        source_part="",
                        sink_part=sink_part,
                        role="value",
                    )
                )
    return tuple(out)


def storage_dependences(nest: Nest) -> tuple[_Dep, ...]:
    """Storage-reuse dependences (WAR and WAW) of ``nest``."""
    out = [
        dataclasses.replace(dep, role="storage")
        for dep in nest.deps
        if dep.kind in ("war", "waw")
    ]
    out.extend(
        dataclasses.replace(dep, role="storage")
        for dep in nest.within
    )
    return tuple(out)


# }}}


# {{{ Memory cost estimation and renameability analysis


def _dtype_bytes(dtype: Any) -> int | None:
    """Element byte width for ``dtype``, or ``None`` if symbolic/unknown."""
    import numpy as np

    from loopty.ir.contract import native_storage

    try:
        storage = native_storage(dtype)
        return int(np.dtype(storage).itemsize)
    except Exception:  # noqa: BLE001 - symbolic dtype
        return None


def memory_cost_text(
    term: Term, array: str, extra_axes: Sequence[Any] = ()
) -> str:
    """Human-readable extra memory cost for duplicating/expanding ``array``."""
    types = dict((*term.params, *term.temporaries, *term.tables))
    arr_type = types.get(array)
    if arr_type is None or not hasattr(arr_type, "axes"):
        return "an array of the same shape"
    axes = [*extra_axes, *arr_type.axes]
    # Multiply constant integer axes together; keep symbolic axes legible.
    const_prod = 1
    sym_parts: list[str] = []
    for axis in axes:
        if isinstance(axis, int):
            const_prod *= axis
        else:
            sym_parts.append(str(axis))
    itemsize = _dtype_bytes(arr_type.dtype)
    if itemsize is not None:
        total_const = const_prod * itemsize
        if not sym_parts:
            return f"{total_const} bytes"
        if total_const == 1:
            return f"{' * '.join(sym_parts)} bytes"
        return f"{' * '.join(sym_parts)} * {total_const} bytes"
    elems = (
        str(const_prod)
        if not sym_parts
        else (
            " * ".join(sym_parts)
            if const_prod == 1
            else f"{const_prod} * {' * '.join(sym_parts)}"
        )
    )
    return f"{elems} elements"


def _loop_upper_extent(stmt: Stmt, loop: str) -> Any | None:
    """Extract upper bound ``extent`` where ``0 <= loop < extent`` on ``stmt``."""
    import islpy as isl

    from loopty.schedule.helpers import _set_over
    from loopty.verify.isl_bridge import aff_to_expr

    if loop not in stmt.inames:
        return None
    dom = _set_over(stmt)
    pos = stmt.inames.index(loop)
    # Project out all other set dimensions to inspect loop's range.
    proj = dom
    if pos + 1 < proj.dim(isl.dim_type.set):
        proj = proj.project_out(
            isl.dim_type.set, pos + 1, proj.dim(isl.dim_type.set) - pos - 1
        )
    if pos > 0:
        proj = proj.project_out(isl.dim_type.set, 0, pos)
    if proj.is_empty():
        return None
    # Require lower bound >= 0.
    zero = isl.Val.int_from_si(proj.get_ctx(), 0)
    nonneg = isl.Set.universe(proj.get_space()).lower_bound_val(
        isl.dim_type.set, 0, zero
    )
    neg = proj.intersect(nonneg.complement())
    if not neg.is_empty():
        return None
    try:
        upper = proj.dim_max(0)
    except Exception:  # noqa: BLE001
        return None
    pieces: list[tuple[isl.Set, isl.Aff]] = []
    upper.foreach_piece(lambda s, a: pieces.append((s, a)))
    if len(pieces) != 1:
        return None
    max_expr = aff_to_expr(pieces[0][1])
    # Exclusive extent = max_val + 1
    from loopty.ir.expr import eval_expr

    try:
        return int(eval_expr(max_expr + 1, {}))
    except Exception:  # noqa: BLE001
        return max_expr + 1


def _writer_groups(nest: Nest, array: str) -> list[tuple[str, ...]]:
    """Partition statements writing ``array`` into coupled value-flow groups.

    Two writers are in the same group if any single syntactic read sees values
    from both, or if one is an ``accumulate`` updating values written by the
    other.
    """
    import islpy as isl

    from loopty.ir.flow import statement_accesses

    term = nest.term
    writers = [
        stmt.id
        for stmt in term.stmts
        if stmt.assignee.array == array and stmt.kind != "evaluate"
    ]
    if len(writers) <= 1:
        return [tuple(writers)] if writers else []

    parent = {wid: wid for wid in writers}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    layout = nest.layout
    writer_set = set(writers)
    for stmt in term.stmts:
        for access in statement_accesses(stmt, term):
            acc_array, _indices, kind, _inames, _domain = access
            if acc_array != array or kind == "write":
                continue
            sources = _value_sources(nest, stmt, access)
            if sources is None or sources.is_empty():
                continue
            seen = []
            rng = sources.range()
            for wid in writers:
                w_idx = layout.index(wid)
                if not rng.fix_val(isl.dim_type.set, 0, w_idx).is_empty():
                    seen.append(wid)
            for first, second in zip(seen, seen[1:], strict=False):
                union(first, second)
            if kind == "acc" and stmt.id in writer_set:
                for wid in seen:
                    union(stmt.id, wid)

    groups_by_root: dict[str, list[str]] = {}
    for wid in writers:
        groups_by_root.setdefault(find(wid), []).append(wid)
    return [tuple(g) for g in groups_by_root.values()]


def _final_writer_ids(nest: Nest, array: str) -> set[str] | None:
    """Writer statement ids that supply any cell's final value in ``array``.

    Returns ``None`` if non-affine subscripts prevent exact determination.
    """
    import islpy as isl

    term = nest.term
    writers = [
        stmt
        for stmt in term.stmts
        if stmt.assignee.array == array and stmt.kind != "evaluate"
    ]
    if not writers:
        return set()
    if not all(nest._told(stmt.assignee.indices) for stmt in writers):
        return None
    stored = nest.stores(array)
    if stored is None or stored.is_empty():
        return set()
    # stored: writer_instance -> cell; reverse: cell -> writer_instance
    last = (
        stored.reverse()
        .apply_range(nest.time)
        .lexmax()
        .apply_range(nest.time.reverse())
        .intersect_range(nest.instances)
        .coalesce()
    )
    rng = last.range()
    layout = nest.layout
    return {
        stmt.id
        for stmt in writers
        if not rng.fix_val(isl.dim_type.set, 0, layout.index(stmt.id)).is_empty()
    }


def _loop_carried_storage_loops(nest: Nest, array: str) -> tuple[str, ...]:
    """Outer loops shared by all statements touching ``array`` that carry WAR/WAW."""
    import islpy as isl

    from loopty.ir.flow import statement_accesses

    term = nest.term
    layout = nest.layout
    touching = [
        stmt
        for stmt in term.stmts
        if stmt.assignee.array == array
        or any(acc[0] == array for acc in statement_accesses(stmt, term))
    ]
    if not touching:
        return ()
    common = [
        loop for loop in nest.order if all(loop in stmt.inames for stmt in touching)
    ]
    if not common:
        return ()
    storage_deps = [d for d in nest.storage_deps if d.array == array]
    if not storage_deps:
        return ()
    carried: list[str] = []
    for loop in common:
        found = False
        for dep in storage_deps:
            src_coords = layout.coords[dep.source]
            sink_coords = layout.coords[dep.sink]
            if loop not in src_coords or loop not in sink_coords:
                continue
            sx = 1 + src_coords.index(loop)
            sy = 1 + sink_coords.index(loop)
            eq = dep.relation.equate(isl.dim_type.in_, sx, isl.dim_type.out, sy)
            if not dep.relation.subtract(eq).is_empty():
                found = True
                break
        if found:
            carried.append(loop)
    return tuple(carried)


def _can_rename_array(
    nest: Nest, array: str
) -> tuple[bool, str, tuple[str, ...]]:
    """Whether ``array`` can be renamed, the hint call, and extra expansion loops.

    Returns ``(renamable, hint_text, along_loops)``.
    """
    term = nest.term
    own = {name for name, _ in term.temporaries} - {term.result}
    is_scratch = array in own
    groups = _writer_groups(nest, array)

    if len(groups) >= 2:
        if is_scratch:
            return True, f"sched.rename({array})", ()
        # Caller-visible output parameter: renamable if at least one earlier
        # write group is completely overwritten before kernel exit.
        finals = _final_writer_ids(nest, array)
        if finals is not None:
            earlier = [g for g in groups if not (set(g) & finals)]
            if earlier:
                return True, f"sched.rename({array})", ()
        return False, "", ()

    if is_scratch:
        carried = _loop_carried_storage_loops(nest, array)
        if carried:
            stmt_map = {s.id: s for s in term.stmts}
            writers = [s for s in term.stmts if s.assignee.array == array]
            if writers and all(
                _loop_upper_extent(stmt_map[writers[0].id], lp) is not None
                for lp in carried
            ):
                along_arg = (
                    carried[0]
                    if len(carried) == 1
                    else "(" + ", ".join(carried) + ")"
                )
                return True, f"sched.rename({array}, along={along_arg})", carried

    return False, "", ()


def storage_refusal_hint(
    schedule: Schedule, dep: _Dep, *, violated_value: bool
) -> str:
    """Diagnostic suffix when a refusal is caused purely by storage reuse."""
    if (
        violated_value
        or dep.window is not None
        or dep.through
        or dep.within_read is not None
        or dep.kind not in ("war", "waw")
    ):
        return ""
    from loopty.schedule.nest import settled_nest_of

    nest = settled_nest_of(schedule._term)
    array = dep.array
    shown = schedule._shown_array(array)
    renamable, hint, along = _can_rename_array(nest, array)
    if renamable:
        extra_axes: list[Any] = []
        if along:
            writer = next(
                (s for s in schedule._term.stmts if s.assignee.array == array), None
            )
            if writer is not None:
                for lp in along:
                    ext = _loop_upper_extent(writer, lp)
                    if ext is not None:
                        extra_axes.append(ext)
        cost = memory_cost_text(schedule._term, array, extra_axes)
        return (
            f"; only the reuse of {shown} forbids this. "
            f"Give the second {shown} its own array: `{hint}` (costs {cost})"
        )
    return (
        f"; only the reuse of {shown} forbids this "
        "(storage dependence, not a value dependence)"
    )


# }}}


# {{{ MinimalOrder inspection (Schedule.minimal_order())


@dataclass(frozen=True)
class OrderEdge:
    """One ordering edge of a kernel: value, storage reuse, or commuting update."""

    role: Literal["value", "storage", "update"]
    kind: str
    array: str
    source: str
    sink: str
    relation: Any
    summary: str
    renamable: bool = False
    rename_hint: str = ""
    memory_cost: str = ""


@dataclass(frozen=True)
class MinimalOrder:
    """What the mathematics of a kernel requires to stay in order, and what is free."""

    name: str
    values: tuple[OrderEdge, ...]
    storage: tuple[OrderEdge, ...]
    updates: tuple[OrderEdge, ...]
    value_relation: Any
    storage_relation: Any
    free_loops: tuple[str, ...]
    storage_blocked_loops: Mapping[str, tuple[str, ...]]

    def __str__(self) -> str:
        lines = [f"Minimal order of {self.name}:"]
        if self.values:
            lines.append("  Required by values (mathematics):")
            for edge in self.values:
                lines.append(f"    {edge.summary}")
        else:
            lines.append(
                "  Required by values (mathematics): none (all reads are inputs)"
            )
        if self.storage:
            lines.append("  Added only by storage reuse:")
            for edge in self.storage:
                extra = ""
                if edge.renamable and edge.rename_hint:
                    extra = f" -> {edge.rename_hint} (+{edge.memory_cost})"
                lines.append(f"    {edge.summary}{extra}")
        else:
            lines.append("  Added only by storage reuse: none")
        if self.updates:
            lines.append("  Commuting updates (free in exact arithmetic):")
            for edge in self.updates:
                lines.append(f"    {edge.summary}")
        if self.free_loops:
            parts = []
            for loop in self.free_loops:
                blocked = self.storage_blocked_loops.get(loop)
                if blocked:
                    parts.append(
                        f"{loop} (blocked only by reuse of {', '.join(blocked)})"
                    )
                else:
                    parts.append(loop)
            lines.append(f"  Loops free in the minimal order: {', '.join(parts)}")
        else:
            lines.append("  Loops free in the minimal order: none")
        return "\n".join(lines)


def _carried_by_loop(
    deps: Iterable[_Dep], layout: Any, loop: str
) -> list[_Dep]:
    """Return dependences in ``deps`` carried across distinct iterations of ``loop``."""
    import islpy as isl

    carried: list[_Dep] = []
    for dep in deps:
        src_coords = layout.coords[dep.source]
        sink_coords = layout.coords[dep.sink]
        if loop not in src_coords or loop not in sink_coords:
            continue
        sx = 1 + src_coords.index(loop)
        sy = 1 + sink_coords.index(loop)
        eq = dep.relation.equate(isl.dim_type.in_, sx, isl.dim_type.out, sy)
        if not dep.relation.subtract(eq).is_empty():
            carried.append(dep)
    return carried


def minimal_order(schedule: Schedule) -> MinimalOrder:
    """Compute the minimal mathematical order of ``schedule``'s kernel.

    Separates true value dependences (what the mathematics requires) from
    storage-reuse dependences (WAR/WAW) and commuting updates, always on the
    original kernel as written (before loop transforms).
    """
    from loopty.schedule.nest import settled_nest_of

    nest = settled_nest_of(schedule._term)
    term = nest.term
    layout = nest.layout
    stmt_text = {s.id: (s.text or s.id) for s in term.stmts}

    def edge_from(
        dep: _Dep, role: Literal["value", "storage", "update"]
    ) -> OrderEdge:
        shown = schedule._shown_array(dep.array)
        src_label = f"{dep.source} ({stmt_text[dep.source]})"
        sink_label = f"{dep.sink} ({stmt_text[dep.sink]})"
        if role == "value":
            summary = f"{src_label} -> {sink_label} via {shown} (value)"
            return OrderEdge(
                role=role,
                kind=dep.kind,
                array=dep.array,
                source=dep.source,
                sink=dep.sink,
                relation=dep.relation,
                summary=summary,
            )
        if role == "storage":
            renamable, hint, along = _can_rename_array(nest, dep.array)
            extra_axes: list[Any] = []
            if renamable and along:
                writer = next(
                    (s for s in term.stmts if s.assignee.array == dep.array), None
                )
                if writer is not None:
                    for lp in along:
                        ext = _loop_upper_extent(writer, lp)
                        if ext is not None:
                            extra_axes.append(ext)
            cost = memory_cost_text(term, dep.array, extra_axes) if renamable else ""
            summary = f"{src_label} -> {sink_label} via {shown} ({dep.kind})"
            return OrderEdge(
                role=role,
                kind=dep.kind,
                array=dep.array,
                source=dep.source,
                sink=dep.sink,
                relation=dep.relation,
                summary=summary,
                renamable=renamable,
                rename_hint=hint,
                memory_cost=cost,
            )
        summary = f"{src_label} <-> {sink_label} on {shown} (commuting update)"
        return OrderEdge(
            role=role,
            kind=dep.kind,
            array=dep.array,
            source=dep.source,
            sink=dep.sink,
            relation=dep.relation,
            summary=summary,
        )

    val_edges = tuple(edge_from(d, "value") for d in nest.value_deps)
    sto_edges = tuple(edge_from(d, "storage") for d in nest.storage_deps)
    upd_edges = tuple(edge_from(d, "update") for d in nest.updates)

    free_loops: list[str] = []
    storage_blocked: dict[str, tuple[str, ...]] = {}
    for loop in nest.order:
        if not _carried_by_loop(nest.value_deps, layout, loop):
            free_loops.append(loop)
            sto = _carried_by_loop(nest.storage_deps, layout, loop)
            if sto:
                storage_blocked[loop] = tuple(dict.fromkeys(d.array for d in sto))

    return MinimalOrder(
        name=term.name,
        values=val_edges,
        storage=sto_edges,
        updates=upd_edges,
        value_relation=nest.value_order,
        storage_relation=nest.storage_order,
        free_loops=tuple(free_loops),
        storage_blocked_loops=storage_blocked,
    )


# }}}


# {{{ Checked Schedule.rename(...) step


def _fresh_name(base: str, taken: set[str], preferred: str | None = None) -> str:
    """Pick a fresh valid identifier not in ``taken``."""
    if preferred is not None:
        if not isinstance(preferred, str) or not preferred.isidentifier():
            raise ValueError(
                f"rename: name= must be a valid identifier, got {preferred!r}"
            )
        if preferred in taken:
            raise ValueError(f"rename: array name {preferred!r} is already in use")
        taken.add(preferred)
        return preferred
    n = 1
    while f"{base}_{n}" in taken:
        n += 1
    out = f"{base}_{n}"
    taken.add(out)
    return out


def _rewrite_expr_array(
    expr: Any,
    old_array: str,
    replace_sub: Any,
) -> Any:
    """Walk ``expr`` and apply ``replace_sub(subscript_or_access)`` on ``old_array``."""
    from lanky.terms import init_args

    from loopty.ir.expr import (
        EXPR_NODE_TYPES,
        SUBSCRIPT_TYPES,
        VAR_TYPES,
    )
    from loopty.ir.term import Access, Reduction

    if expr is None:
        return None
    if isinstance(expr, Reduction):
        return dataclasses.replace(
            expr,
            body=_rewrite_expr_array(expr.body, old_array, replace_sub),
            clause=_rewrite_expr_array(expr.clause, old_array, replace_sub),
        )
    if isinstance(expr, Access):
        new_idx = tuple(
            _rewrite_expr_array(i, old_array, replace_sub) for i in expr.indices
        )
        cur = Access(expr.array, new_idx)
        return replace_sub(cur) if expr.array == old_array else cur
    if isinstance(expr, SUBSCRIPT_TYPES):
        agg = expr.aggregate
        new_idx = tuple(
            _rewrite_expr_array(i, old_array, replace_sub)
            for i in expr.index_tuple
        )
        idx_arg = new_idx[0] if len(new_idx) == 1 else new_idx
        sub_cur = _lanky_Subscript(agg, idx_arg)
        if isinstance(agg, VAR_TYPES) and agg.name == old_array:
            return replace_sub(sub_cur)
        return sub_cur
    if isinstance(expr, tuple):
        return tuple(_rewrite_expr_array(item, old_array, replace_sub) for item in expr)
    if isinstance(expr, EXPR_NODE_TYPES):
        args = init_args(expr)
        new_args = tuple(
            _rewrite_expr_array(arg, old_array, replace_sub) for arg in args
        )
        if all(a is b for a, b in zip(args, new_args, strict=True)):
            return expr
        return type(expr)(*new_args)
    return expr


def _expand_scratch_along(
    schedule: Schedule,
    nest: Nest,
    array: str,
    along_loops: tuple[str, ...],
    name: str | None,
    text: str,
    recipe: tuple[str, tuple, dict],
) -> Schedule:
    """Expand scratch ``array`` along enclosing loop(s) ``along_loops``."""

    from loopty.ir.flow import statement_accesses
    from loopty.ir.term import Access, ArrType
    from loopty.schedule import rewrites
    from loopty.schedule.helpers import IllegalCast

    term = nest.term
    own = dict(term.temporaries)
    if array not in own or array == term.result:
        raise IllegalCast(
            f"{text} illegal: {array} is a caller parameter and cannot be expanded "
            "along a loop"
        )
    old_type = own[array]
    if not isinstance(old_type, ArrType):
        raise IllegalCast(f"{text} illegal: {array} is not an array")

    # Verify all statements touching `array` are enclosed in `along_loops`.
    touching = [
        stmt
        for stmt in term.stmts
        if stmt.assignee.array == array
        or any(acc[0] == array for acc in statement_accesses(stmt, term))
    ]
    if not touching:
        raise IllegalCast(f"{text} illegal: no statement touches {array}")
    for lp in along_loops:
        for stmt in touching:
            if lp not in stmt.inames:
                raise IllegalCast(
                    f"{text} illegal: statement {stmt.id} touches {array} outside "
                    f"loop {lp}"
                )

    extents: list[Any] = []
    for lp in along_loops:
        ext = _loop_upper_extent(touching[0], lp)
        if ext is None:
            raise IllegalCast(
                f"{text} illegal: cannot determine a non-negative affine extent "
                f"for loop {lp}"
            )
        extents.append(ext)

    taken = {
        *(n for n, _ in term.params),
        *(n for n, _ in term.temporaries),
        *(n for n, _ in term.tables),
        *term.sizes,
    }
    new_name = _fresh_name(array, taken, name)
    new_type = ArrType(
        axes=(*extents, *old_type.axes),
        dtype=old_type.dtype,
        ragged=(*(False for _ in extents), *old_type.ragged),
    )
    prefix_vars = tuple(_lanky_Var(lp) for lp in along_loops)

    def _replace_sub(node: Any) -> Any:
        if isinstance(node, Access):
            return Access(new_name, (*prefix_vars, *node.indices))
        new_idx = (*prefix_vars, *node.index_tuple)
        return _lanky_Subscript(
            _lanky_Var(new_name), new_idx[0] if len(new_idx) == 1 else new_idx
        )

    new_stmts = []
    origins = []
    for stmt in term.stmts:
        if stmt in touching:
            new_assignee = _rewrite_expr_array(stmt.assignee, array, _replace_sub)
            new_expr = _rewrite_expr_array(stmt.expr, array, _replace_sub)
            new_guard = _rewrite_expr_array(stmt.guard, array, _replace_sub)
            new_lets = tuple(
                _rewrite_expr_array(lt, array, _replace_sub) for lt in stmt.lets
            )
            new_path = tuple(
                (_rewrite_expr_array(cond, array, _replace_sub), pts)
                for cond, pts in stmt.path
            )
            new_stmt = dataclasses.replace(
                stmt,
                assignee=new_assignee,
                expr=new_expr,
                guard=new_guard,
                lets=new_lets,
                path=new_path,
            )
        else:
            new_stmt = stmt
        new_stmts.append(new_stmt)
        origin_at = tuple((iname, _lanky_Var(iname)) for iname in stmt.inames)
        origins.append((stmt.id, (rewrites.Origin(stmt.id, origin_at),)))

    new_temps = tuple(
        (new_name, new_type) if n == array else (n, t)
        for n, t in term.temporaries
    )
    new_scratch = tuple(
        new_name if n == array else n for n in term.scratch
    )
    new_scoped = tuple(
        st for st in term.scoped_temporaries if st.name != array
    )
    after = dataclasses.replace(
        term,
        temporaries=new_temps,
        scratch=new_scratch,
        scoped_temporaries=new_scoped,
        stmts=tuple(new_stmts),
    )
    record = rewrites.Rewrite(
        step=text,
        stmts=tuple(origins),
        dropped=(array,),
        renamed=((array, (new_name,)),),
    )
    rewrites.rewritten(term, after, record, schedule=schedule, recipe=recipe)
    out = rewrites.rescheduled(schedule, after, text, recipe)
    out._facts = (*out._facts, out._order_fact(text, recipe))
    return out


def _split_write_groups(
    schedule: Schedule,
    nest: Nest,
    array: str,
    groups: list[tuple[str, ...]],
    name: str | None,
    text: str,
    recipe: tuple[str, tuple, dict],
) -> Schedule:
    """Give disjoint write groups of ``array`` separate arrays."""
    import islpy as isl
    from lanky.terms import structurally_equal

    from loopty.ir.flow import statement_accesses
    from loopty.ir.term import Access, ArrType
    from loopty.schedule import rewrites
    from loopty.schedule.helpers import IllegalCast

    term = nest.term
    layout = nest.layout
    own = {n for n, _ in term.temporaries} - {term.result}
    is_scratch = array in own
    all_types = dict((*term.params, *term.temporaries, *term.tables))
    old_type = all_types.get(array)
    if not isinstance(old_type, ArrType):
        raise IllegalCast(f"{text} illegal: {array} is not an array")

    # Decide which groups stay in `array` vs which get fresh scratch arrays.
    keep_in_original: set[int] = set()
    if is_scratch:
        keep_in_original.add(0)
    else:
        finals = _final_writer_ids(nest, array)
        if finals is None:
            raise IllegalCast(
                f"{text} illegal: cannot determine final writes of caller "
                f"parameter {array} (non-affine subscripts)"
            )
        for gi, group in enumerate(groups):
            if set(group) & finals:
                keep_in_original.add(gi)
        # Also keep any group that shares a read with initial caller memory.
        for stmt in term.stmts:
            for access in statement_accesses(stmt, term):
                if access[0] != array or access[2] == "write":
                    continue
                sources = _value_sources(nest, stmt, access)
                if sources is None or sources.is_empty():
                    continue
                read_dom = access[4].align_params(sources.domain().get_space())
                src_dom = sources.domain().align_params(read_dom.get_space())
                if not read_dom.subtract(src_dom).is_empty():
                    rng = sources.range()
                    for gi, group in enumerate(groups):
                        if any(
                            not rng.fix_val(
                                isl.dim_type.set, 0, layout.index(wid)
                            ).is_empty()
                            for wid in group
                        ):
                            keep_in_original.add(gi)
        if len(keep_in_original) == len(groups):
            raise IllegalCast(
                f"{text} illegal: every write to caller parameter {array} "
                "contributes to its final values or shares a read with its "
                "initial input"
            )

    taken = {
        *(n for n, _ in term.params),
        *(n for n, _ in term.temporaries),
        *(n for n, _ in term.tables),
        *term.sizes,
    }
    group_array: dict[int, str] = {}
    new_arrays: list[tuple[str, ArrType]] = []
    # Respect `name` for the first newly allocated array.
    preferred_left = name
    for gi in range(len(groups)):
        if gi in keep_in_original:
            group_array[gi] = array
        else:
            fresh = _fresh_name(array, taken, preferred_left)
            preferred_left = None
            group_array[gi] = fresh
            new_arrays.append((fresh, old_type))

    writer_to_array: dict[str, str] = {
        wid: group_array[gi]
        for gi, group in enumerate(groups)
        for wid in group
    }

    # For each statement, determine which array each syntactic read of `array` sees.
    read_targets: dict[str, list[tuple[tuple[Any, ...], str]]] = {}
    for stmt in term.stmts:
        entries: list[tuple[tuple[Any, ...], str]] = []
        for access in statement_accesses(stmt, term):
            acc_array, indices, kind, _inames, _domain = access
            if acc_array != array or kind == "write":
                continue
            sources = _value_sources(nest, stmt, access)
            if sources is None or sources.is_empty():
                entries.append((tuple(indices), array))
                continue
            rng = sources.range()
            seen_targets: set[str] = set()
            for wid, target in writer_to_array.items():
                if not rng.fix_val(
                    isl.dim_type.set, 0, layout.index(wid)
                ).is_empty():
                    seen_targets.add(target)
            if len(seen_targets) > 1:
                raise IllegalCast(
                    f"{text} illegal: a read of {array} in {stmt.id} sees values "
                    "from more than one renamed array"
                )
            entries.append((tuple(indices), next(iter(seen_targets), array)))
        read_targets[stmt.id] = entries

    new_stmts = []
    origins = []
    for stmt in term.stmts:
        entries = read_targets[stmt.id]

        def _replace_read(node: Any, _entries: Any = entries) -> Any:
            if isinstance(node, Access):
                return node
            idx_tuple = node.index_tuple
            for pat, target in _entries:
                if len(pat) == len(idx_tuple) and all(
                    structurally_equal(a, b)
                    for a, b in zip(pat, idx_tuple, strict=True)
                ):
                    if target == array:
                        return node
                    return _lanky_Subscript(_lanky_Var(target), node.index)
            return node

        new_assignee = stmt.assignee
        if stmt.id in writer_to_array and writer_to_array[stmt.id] != array:
            new_assignee = Access(writer_to_array[stmt.id], stmt.assignee.indices)
        new_expr = _rewrite_expr_array(stmt.expr, array, _replace_read)
        new_guard = _rewrite_expr_array(stmt.guard, array, _replace_read)
        new_lets = tuple(
            _rewrite_expr_array(lt, array, _replace_read) for lt in stmt.lets
        )
        new_path = tuple(
            (_rewrite_expr_array(cond, array, _replace_read), pts)
            for cond, pts in stmt.path
        )
        new_stmt = dataclasses.replace(
            stmt,
            assignee=new_assignee,
            expr=new_expr,
            guard=new_guard,
            lets=new_lets,
            path=new_path,
        )
        new_stmts.append(new_stmt)
        origin_at = tuple((iname, _lanky_Var(iname)) for iname in stmt.inames)
        origins.append((stmt.id, (rewrites.Origin(stmt.id, origin_at),)))

    made_names = tuple(dict.fromkeys([array, *(n for n, _ in new_arrays)]))
    after = dataclasses.replace(
        term,
        temporaries=(*term.temporaries, *new_arrays),
        stmts=tuple(new_stmts),
    )
    record = rewrites.Rewrite(
        step=text,
        stmts=tuple(origins),
        renamed=((array, made_names),),
    )
    rewrites.rewritten(term, after, record, schedule=schedule, recipe=recipe)
    out = rewrites.rescheduled(schedule, after, text, recipe)
    out._facts = (*out._facts, out._order_fact(text, recipe))
    return out


def rename_schedule(
    schedule: Schedule,
    array: Any,
    *,
    along: Any = None,
    name: str | None = None,
) -> Schedule:
    """Give reused storage of ``array`` its own array (checked by ISL).

    - For a scratch array or output parameter with multiple disjoint write
      epochs, gives the reused writes a fresh scratch array while keeping a
      caller-visible parameter's final values in the original parameter.
    - For a scratch array reused across iterations of an enclosing loop (either
      passed via ``along=`` or inferred automatically), expands the scratch
      array along those loop axis/axes.
    """
    from loopty.schedule.helpers import IllegalCast, _call_text
    from loopty.schedule.nest import settled_nest_of

    kwargs: dict[str, Any] = {}
    if along is not None:
        kwargs["along"] = along
    if name is not None:
        kwargs["name"] = name
    recipe = ("rename", (array,), kwargs)
    text = _call_text(recipe)
    schedule._term_step_refused(text, text)

    arr_name = (
        array
        if isinstance(array, str)
        and array in {
            *(n for n, _ in schedule._term.params),
            *(n for n, _ in schedule._term.temporaries),
        }
        else schedule._array(array, text)
    )
    nest = settled_nest_of(schedule._term)

    if along is not None:
        raw_along = tuple(along) if isinstance(along, tuple | list) else (along,)
        if not raw_along:
            raise ValueError(f"{text}: along= cannot be empty")
        along_loops = tuple(
            lp if isinstance(lp, str) and lp in nest.order else schedule._loop(lp, text)
            for lp in raw_along
        )
        return _expand_scratch_along(
            schedule, nest, arr_name, along_loops, name, text, recipe
        )

    groups = _writer_groups(nest, arr_name)
    if len(groups) >= 2:
        return _split_write_groups(
            schedule, nest, arr_name, groups, name, text, recipe
        )

    # Single writer group: check for loop-carried storage reuse on a scratch array.
    own = {n for n, _ in nest.term.temporaries} - {nest.term.result}
    if arr_name in own:
        carried = _loop_carried_storage_loops(nest, arr_name)
        if carried:
            return _expand_scratch_along(
                schedule, nest, arr_name, carried, name, text, recipe
            )

    raise IllegalCast(
        f"{text} illegal: {arr_name} has no separable storage reuse to rename"
    )


# }}}
