"""Window contraction: an array kept in the cells that are live at once."""

from __future__ import annotations

import inspect
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import islpy as isl
import pymbolic.primitives as prim

from loopty.ir import flow, idx
from loopty.ir.expr import (
    ADD_TYPES,
    EXPR_NODE_TYPES,
    REMAINDER_TYPES,
    SUBSCRIPT_TYPES,
    VAR_TYPES,
    eval_expr,
)
from loopty.ir.term import Stmt, Term
from loopty.ir.visitor import substitute_expr

__all__ = [
    "Access",
    "Placement",
    "WindowError",
    "accesses",
    "clobbers",
    "earlier",
    "infer",
    "live_pairs",
    "normalize_pad",
    "placement_of",
    "window_accesses",
]


class WindowError(ValueError):
    """A contraction that cannot be asked, with what stands in the way."""


def _render(expr: Any) -> str:
    """A slot's expression as Python writes it: ``j % 3``, ``2*b + 1``."""
    return str(expr)


def normalize_pad(
    pad: int | Sequence[int] | None, ndim: int, text: str = "contract()"
) -> tuple[int, ...]:
    """Normalize bank-conflict stride padding to one non-negative int per axis."""
    if pad is None or (isinstance(pad, int) and not isinstance(pad, bool) and pad == 0):
        return (0,) * ndim
    if isinstance(pad, bool):
        raise WindowError(
            f"{text}: pad must be a non-negative integer or tuple, not {pad!r}"
        )
    if isinstance(pad, int):
        if pad < 0:
            raise WindowError(f"{text}: pad must be non-negative, not {pad!r}")
        if ndim == 0:
            raise WindowError(f"{text}: cannot pad a 0-dimensional placement")
        return (*(0 for _ in range(ndim - 1)), pad)
    if isinstance(pad, tuple | list):
        if len(pad) != ndim:
            raise WindowError(
                f"{text}: pad has {len(pad)} entries, and the window has {ndim} axes"
            )
        out: list[int] = []
        for entry in pad:
            if isinstance(entry, bool) or not isinstance(entry, int) or entry < 0:
                raise WindowError(
                    f"{text}: each pad entry must be a non-negative integer, "
                    f"not {entry!r}"
                )
            out.append(entry)
        return tuple(out)
    raise TypeError(
        f"{text}: pad must be a non-negative integer or tuple of integers, not {pad!r}"
    )


@dataclass(frozen=True, eq=False)
class Placement:
    """Where each cell of a contracted array is kept: a slot of its window."""

    names: tuple[str, ...]
    slots: tuple[Any, ...]
    pad: tuple[int, ...] = ()

    @property
    def normalized_pad(self) -> tuple[int, ...]:
        """Per-axis padding of length ``len(self.slots)``."""
        if not self.pad:
            return (0,) * len(self.slots)
        return self.pad

    @property
    def text(self) -> str:
        """``lambda j: j % 3``: the placement as the Python it is."""
        if len(self.slots) == 1:
            body = _render(self.slots[0])
        else:
            body = "(" + ", ".join(_render(slot) for slot in self.slots) + ")"
        return f"lambda {', '.join(self.names)}: {body}"

    def __repr__(self) -> str:
        return self.text

    def __str__(self) -> str:
        return self.text

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, Placement)
            and other.text == self.text
            and other.normalized_pad == self.normalized_pad
        )

    def __hash__(self) -> int:
        pad = self.normalized_pad
        return hash((self.text, pad) if any(pad) else self.text)

    def at(self, indices: Sequence[Any]) -> tuple[Any, ...]:
        """The slot of the cell ``indices``, as terms in what they are in."""
        mapping = {name: index for name, index in zip(self.names, indices, strict=True)}
        return tuple(substitute_expr(slot, mapping) for slot in self.slots)

    def slot_text(self, indices: Sequence[Any] | None = None) -> str:
        """``j % 3``, or ``(a, b)``: the slot of a cell, in words for a message."""
        slots = self.slots if indices is None else self.at(indices)
        if len(slots) == 1:
            return _render(slots[0])
        return "(" + ", ".join(_render(slot) for slot in slots) + ")"

    def isl_map(self) -> isl.Map:
        """``{ [c0, c1] -> [slot0] }``: the placement as an isl map."""
        cells = [f"c{k}'" for k in range(len(self.names))]
        from lanky.ir import Var

        renaming = {
            name: Var(cell)
            for name, cell in zip(self.names, cells, strict=True)
        }
        texts = [idx.isl_expr(substitute_expr(slot, renaming)) for slot in self.slots]
        return isl.Map(f"{{ [{', '.join(cells)}] -> [{', '.join(texts)}] }}")


def placement_of(
    given: Any,
    rank: int,
    array: str,
    text: str,
    *,
    pad: int | Sequence[int] = 0,
) -> Placement:
    """The placement an author gave, read off the Python function it is."""
    if isinstance(given, Placement):
        if len(given.names) != rank:
            raise WindowError(
                f"{text}: the placement {given} takes {len(given.names)} indices, "
                f"and {array} has {rank} axes"
            )
        if pad:
            pad_tuple = normalize_pad(pad, len(given.slots), text)
            norm = pad_tuple if any(pad_tuple) else ()
            return Placement(given.names, given.slots, norm)
        return given
    example = "lambda j: j % 3" if rank == 1 else "lambda e, a, b: b"
    if not callable(given):
        raise TypeError(
            f"{text}: a placement is a function from the indices of a cell of "
            f"{array} to the indices of its slot, as {example} is, not {given!r}"
        )
    try:
        parameters = list(inspect.signature(given).parameters.values())
    except (TypeError, ValueError) as exc:
        raise TypeError(
            f"{text}: the placement has no signature Python can read ({exc}); "
            f"write it as a lambda, {example}"
        ) from None
    positional = (
        inspect.Parameter.POSITIONAL_ONLY,
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
    )
    if len(parameters) != rank or any(p.kind not in positional for p in parameters):
        raise TypeError(
            f"{text}: the placement takes one index per axis of {array}, "
            f"{rank} of them, as {example} does"
        )
    names = tuple(parameter.name for parameter in parameters)
    try:
        from lanky.ir import Var

        result = given(*(Var(name) for name in names))
    except Exception as exc:  # noqa: BLE001 - said in the author's words
        raise WindowError(
            f"{text}: the placement could not be computed on symbolic indices: "
            f"{type(exc).__name__}: {exc}; write it with +, -, * by a number, "
            "// and % by a number"
        ) from None
    slots = tuple(result) if isinstance(result, tuple | list) else (result,)
    if not slots:
        raise WindowError(f"{text}: the placement gives a slot no index")
    for slot in slots:
        if isinstance(slot, bool) or not (isinstance(slot, int) or idx.is_affine(slot)):
            raise WindowError(
                f"{text}: the slot {slot} is not a sum of the indices times "
                "numbers with // and % by a number, which isl and Lean can state"
            )
        free = {node.name for node in _walk(slot) if isinstance(node, VAR_TYPES)}
        if not free <= set(names):
            stray = ", ".join(sorted(free - set(names)))
            raise WindowError(
                f"{text}: the slot {slot} names {stray}, which is not an index of "
                f"{array}; a window's slots are numbers, so write the sizes as "
                "numbers"
            )
    pad_tuple = normalize_pad(pad, len(slots), text)
    return Placement(names, slots, pad_tuple if any(pad_tuple) else ())


def _walk(expr: Any) -> list[Any]:
    """Every node of an expression, the expression first, none of them hashed."""
    from lanky.terms import init_args

    out: list[Any] = []
    stack = [expr]
    while stack:
        node = stack.pop()
        if isinstance(node, tuple | list):
            stack.extend(node)
            continue
        if not isinstance(node, EXPR_NODE_TYPES):
            continue
        out.append(node)
        if isinstance(node, SUBSCRIPT_TYPES):
            stack.extend((node.aggregate, node.index))
        elif isinstance(node, VAR_TYPES):
            continue
        else:
            stack.extend(init_args(node))
    return out


def _aligned(*objs: Any) -> list[Any]:
    """isl objects with one list of parameters, so that isl combines them."""
    out = list(objs)
    for _ in range(2):
        for k, obj in enumerate(out):
            for other in out:
                obj = obj.align_params(other.get_space().params())
            out[k] = obj
    return out


def lift(stmt: Stmt, index: int, width: int) -> isl.Map:
    """``{ [s, x0, x1] -> [i0] : s = index and x0 = i0 and x1 = 0 }``."""
    own = len(stmt.inames)
    source = ", ".join(["s'", *(f"x{k}'" for k in range(width))])
    target = ", ".join(f"i{k}'" for k in range(own))
    constraints = [f"s' = {index}"]
    constraints += [f"x{k}' = i{k}'" for k in range(own)]
    constraints += [f"x{k}' = 0" for k in range(own, width)]
    return isl.Map(f"{{ [{source}] -> [{target}] : {' and '.join(constraints)} }}")


def uniform_access(
    stmt: Stmt,
    index: int,
    width: int,
    inames: Sequence[str],
    domain: isl.Set,
    indices: Sequence[Any],
) -> isl.Map:
    """The cells one access reaches, from the instances of its statement."""
    relation = flow.access_relation(inames, domain, indices)
    extra = len(inames) - len(stmt.inames)
    if extra > 0:
        relation = relation.project_out(isl.dim_type.in_, len(stmt.inames), extra)
    pad = lift(stmt, index, width)
    pad, relation = _aligned(pad, relation)
    return pad.apply_range(relation)


def affine_indices(indices: Sequence[Any]) -> bool:
    """Whether isl reads every index of an access exactly."""
    try:
        for index in indices:
            flow.expr_text(index, None, None)
    except (flow.NonAffine, ValueError):
        return False
    return True


def _in(expr: Any, array: str) -> bool:
    """Whether ``expr`` reads a cell of ``array``."""
    if expr is None:
        return False
    return any(
        isinstance(node, SUBSCRIPT_TYPES)
        and isinstance(node.aggregate, VAR_TYPES)
        and node.aggregate.name == array
        for node in _walk(expr)
    )


@dataclass(frozen=True)
class Access:
    """One access of the contracted array: who makes it, where, at which cell."""

    stmt: Stmt
    kind: str
    indices: tuple[Any, ...]
    inames: tuple[str, ...]
    domain: Any
    part: str


def accesses(term: Term, array: str, stmts: Sequence[Stmt]) -> list[Access]:
    """The accesses of ``array`` the statements ``stmts`` make, writes first."""
    out: list[Access] = []
    for stmt in stmts:
        own = len(stmt.inames)
        for name, indices, kind, inames, domain in flow.statement_accesses(stmt, term):
            if name != array:
                continue
            part = "" if len(inames) == own else "sum" if len(inames) > own else "row"
            kinds = ("write", "read") if kind == "acc" else (kind,)
            for one in kinds:
                out.append(
                    Access(stmt, one, tuple(indices), tuple(inames), domain, part)
                )
    return sorted(out, key=lambda access: access.kind != "write")


def window_accesses(term: Term, window: Any) -> list[Access]:
    """Every access of a window's array: its producers' stores, then the reads."""
    return [
        *(
            access
            for access in accesses(term, window.array, window.producers)
            if access.kind == "write"
        ),
        *(
            access
            for access in accesses(term, window.array, window.readers)
            if access.kind == "read"
        ),
    ]


def point_update(term: Term, array: str) -> Stmt | None:
    """A single sequential FP64 addition at its own dense cell."""
    producers = [
        stmt for stmt in term.stmts
        if stmt.assignee.array == array and stmt.id != f"{array}.zeros"
    ]
    if len(producers) != 1:
        return None
    (writer,) = producers
    dtype = term.array_types[array].dtype
    if (
        writer.kind != "accumulate"
        or writer.exactness != "approx"
        or getattr(dtype, "name", None) != "Real"
        or getattr(dtype, "exactness", None) != "approx"
        or writer.guard is not None or writer.unnarrowed or writer.unrolled
        or source_offsets(producers) != (0,)
    ):
        return None
    # The trace spells += as the previous value plus its operand. Additional
    # reads are treated as ordinary versioned reads by the lifetime check.
    e = writer.expr
    if not isinstance(e, ADD_TYPES) or len(e.children) != 2:
        return None
    old = e.children[0]
    if not (
        isinstance(old, SUBSCRIPT_TYPES)
        and isinstance(old.aggregate, VAR_TYPES)
        and old.aggregate.name == array
        and isinstance(old.index, VAR_TYPES)
        and old.index.name == writer.inames[0]
    ):
        return None
    return writer


def preconditions(
    term: Term,
    array: str,
    gone: frozenset[str],
    text: str,
    named: Any = None,
    shown: Any = None,
    owner: str | None = None,
) -> tuple[list[Stmt], list[Stmt]]:
    """The producers and the readers of ``array``, or why it cannot be contracted."""
    if named is None:

        def named(stmt_id: str) -> str:
            return stmt_id

    owner = owner or term.name
    if array not in dict(term.temporaries) or array in dict(term.checks):
        what = (
            f"a parameter of {owner}, which its caller passes and sees"
            if array in term.param_names
            else f"the flag of a checked point of {owner}"
            if array in dict(term.checks)
            else f"no array of {owner}"
        )
        who = array if shown is None or array in dict(term.checks) else shown(array)
        raise WindowError(
            f"{text}: {who} is {what}, and only an array the program makes "
            "with Arr.zeros_like or Arr.zeros is its own to keep in a window"
        )
    zeros = f"{array}.zeros"
    writers = [
        stmt
        for stmt in term.stmts
        if stmt.assignee.array == array and stmt.id not in gone
    ]
    producers = [stmt for stmt in writers if stmt.id != zeros]
    if not producers:
        raise WindowError(
            f"{text}: nothing in {term.name} stores {array} but its zeros, which a "
            "window does not keep"
        )
    updating = point_update(term, array)
    if updating is not None and zeros not in gone:
        producers = writers  # The dense source initialization is a live value version.
    for producer in producers:
        has_expanded_init = producer.kind == "accumulate" and any(
            p.kind == "assign"
            and p.role == "expanded reduction zero"
            and p.id.startswith(f"{producer.id}_zero")
            for p in producers
        )
        if (
            producer.kind != "assign"
            and producer is not updating
            and not has_expanded_init
        ):
            # A scatter or unsupported update has no checked per-cell
            # initialization and value lifetime in this fragment.
            shown = ", ".join(str(index) for index in producer.assignee.indices)
            cell = f"{array}[{shown}]"
            fix = (
                f"store each cell once, {cell} = ... (a reduce_sum where the "
                f"updates run over a loop), or keep {array} whole"
                if affine_indices(producer.assignee.indices)
                else f"keep {array} whole"
            )
            raise WindowError(
                f"{text}: {named(producer.id)} updates {cell} in place, starting "
                f"from the zeros {array} was made with. The window can retain "
                f"initialization for one dense pointwise FP64 addition; {fix}"
            )
        if not affine_indices(producer.assignee.indices):
            shown = ", ".join(str(index) for index in producer.assignee.indices)
            raise WindowError(
                f"{text}: {named(producer.id)} stores {array}[{shown}], an index isl "
                "cannot read, so which slot it stores into is not known"
            )
        if producer.unnarrowed:
            conjuncts = ", ".join(conjunct for conjunct, _why in producer.unnarrowed)
            raise WindowError(
                f"{text}: {named(producer.id)} stores {array} under a guard isl cannot "
                f"state ({conjuncts}), so which cells it stores is not known"
            )
    readers = [
        stmt
        for stmt in term.stmts
        if stmt.id not in gone
        and stmt.id != zeros
        and any(access.kind == "read" for access in accesses(term, array, [stmt]))
    ]
    if all(any(reader is producer for producer in producers) for reader in readers):
        raise WindowError(f"{text}: nothing in {term.name} reads {array}")
    for reader in readers:
        if _in(reader.guard, array) or any(
            _in(index, array) for index in reader.assignee.indices
        ):
            raise WindowError(
                f"{text}: {named(reader.id)} reads {array} in a guard or in the "
                "subscript of what it stores, which is evaluated where it stores "
                "nothing; a window is taken of an array read in values"
            )
        for access in accesses(term, array, [reader]):
            if access.part == "row" or not affine_indices(access.indices):
                shown = ", ".join(str(index) for index in access.indices)
                raise WindowError(
                    f"{text}: {named(reader.id)} reads {array}[{shown}], an index isl "
                    "cannot read, so which slot it reads is not known"
                )
    return producers, readers


def earlier(schedule: isl.Map, instances: isl.Set) -> isl.Map:
    """``{ a -> b : a runs before b }`` under ``schedule``, over ``instances``."""
    lex = isl.Map.lex_lt(schedule.get_space().range())
    out = schedule.apply_range(lex).apply_range(schedule.reverse())
    out, instances = _aligned(out, instances)
    return out.intersect_domain(instances).intersect_range(instances)


def same_slot(first: isl.Map, second: isl.Map, placement: isl.Map) -> isl.Map:
    """``{ a -> b }``: the cells ``a`` and ``b`` touch share a slot."""
    first, second, placement = _aligned(first, second, placement)
    return first.apply_range(placement).apply_range(
        second.apply_range(placement).reverse()
    )


def source_offsets(producers: Sequence[Stmt]) -> tuple[int, ...] | None:
    """One source loop per producer, writing its coordinate plus a constant."""
    if any(len(p.inames) != 1 or len(p.assignee.indices) != 1 for p in producers):
        return None
    try:
        return tuple(
            idx.translation_offset(p.assignee.indices[0], p.inames[0])
            for p in producers
        )
    except ValueError:
        return None


def last_writers(reads: isl.Map, writes: isl.Map, source: isl.Map) -> isl.Map:
    """The last source write before each (read, cell), including reads in sums."""
    reads, writes, source = _aligned(reads, writes, source)
    # Group by the cell as well as the reading instance. A reduction can
    # observe several cells at the same instance, each with its own writer.
    cell = reads.range_map()
    reader = reads.domain_map()
    same = cell.apply_range(writes.reverse())
    earlier_time = isl.Map.lex_gt(source.get_space().range())
    candidates = same.apply_range(source).intersect(
        reader.apply_range(source).apply_range(earlier_time)
    )
    selected = candidates.lexmax().apply_range(source.reverse()).intersect(same)
    return reader.reverse().apply_range(selected).coalesce()


def clobbers(
    reads: isl.Map, writes: isl.Map, placement: isl.Map, before: isl.Map,
    *, selected: isl.Map | None = None,
) -> isl.Map:
    """``{ r -> [w -> w'] }``: a read whose slot is overwritten before it."""
    reads, writes, placement, before = _aligned(reads, writes, placement, before)
    stored = reads.apply_range(writes.reverse())
    shared = same_slot(writes, writes, placement)
    if selected is None:
        one_cell = writes.apply_range(writes.reverse())
        shared = shared.subtract(one_cell)
    else:
        # Any intervening writer, even another version of the same cell,
        # replaces the value selected in the source program.
        stored = selected
    other = shared.intersect(before)
    late = before.reverse()
    stored, late, other = _aligned(stored, late, other)
    bad = stored.range_product(late).intersect_range(other.wrap())
    if selected is not None:
        # Report a producer moved past its reader as (reader, writer, writer).
        misplaced = stored.subtract(late)
        identical = isl.Map.identity(writes.get_space().domain().map_from_set())
        bad = bad.union(misplaced.range_product(misplaced).intersect_range(
            identical.wrap()
        ))
    return bad


def live_pairs(
    reads: isl.Map, writes: isl.Map, before: isl.Map,
    *, selected: isl.Map | None = None,
) -> isl.Map:
    """The cell read and cells written during the selected value's lifetime."""
    reads, writes, before = _aligned(reads, writes, before)
    stored = reads.apply_range(writes.reverse()) if selected is None else selected
    late = before.reverse()
    writers = writes.domain()
    between = before.intersect_domain(writers).intersect_range(writers)
    stored, late, between = _aligned(stored, late, between)
    # w -> [r -> w'] with r reading what w stored and w' between them
    triples = stored.reverse().range_product(between).intersect_range(late.wrap())
    return triples.range_factor_range().apply_domain(writes).apply_range(writes)


def _without_params(obj: isl.Set) -> isl.Set:
    """``obj`` with its parameters existentially quantified: every size at once."""
    count = obj.dim(isl.dim_type.param)
    if not count:
        return obj
    return obj.move_dims(isl.dim_type.set, 0, isl.dim_type.param, 0, count).project_out(
        isl.dim_type.set, 0, count
    )


def _collide(rank: int, moduli: Mapping[int, int | None], skip: int) -> isl.Map:
    """``{ c -> c' }`` colliding on every axis but ``skip`` under ``moduli``."""
    source = ", ".join(f"c{k}'" for k in range(rank))
    target = ", ".join(f"d{k}'" for k in range(rank))
    constraints = ["1 = 1"]
    for k in range(rank):
        if k == skip:
            continue
        modulus = moduli.get(k)
        if modulus is None:
            constraints.append(f"d{k}' = c{k}'")
        elif modulus > 1:
            constraints.append(f"(d{k}' - c{k}') mod {modulus} = 0")
    return isl.Map(f"{{ [{source}] -> [{target}] : {' and '.join(constraints)} }}")


def infer(
    pairs: isl.Map,
    rank: int,
    extents: Sequence[Any],
    names: Sequence[str],
) -> Placement:
    """The smallest window per axis, outermost first, for the live ``pairs``."""
    moduli: dict[int, int | None] = {}
    identity = isl.Map.identity(
        isl.Space.create_from_names(
            pairs.get_ctx(), set=[f"c{k}'" for k in range(rank)]
        ).map_from_set()
    )
    for axis in range(rank):
        collide = _collide(rank, moduli, axis)
        candidates, collide, same = _aligned(pairs, collide, identity)
        apart = candidates.intersect(collide).subtract(same)
        if apart.is_empty():
            moduli[axis] = 1
            continue
        distances = _without_params(
            apart.deltas()
            .project_out(isl.dim_type.set, 0, axis)
            .project_out(isl.dim_type.set, 1, rank - axis - 1)
        )
        if not distances.is_bounded():
            moduli[axis] = None
            continue
        high = distances.dim_max_val(0).to_python()
        low = distances.dim_min_val(0).to_python()
        modulus = int(max(abs(high), abs(low))) + 1
        extent = extents[axis]
        if isinstance(extent, int) and modulus >= extent:
            moduli[axis] = None
            continue
        moduli[axis] = modulus
    from lanky.ir import Remainder, Var

    slots: list[Any] = []
    for axis, name in enumerate(names):
        modulus = moduli[axis]
        variable = Var(name)
        if modulus is None:
            slots.append(variable)
        elif modulus > 1:
            slots.append(Remainder(variable, modulus))
    return Placement(tuple(names), tuple(slots) if slots else (0,))


def extents_of(
    placement: Placement,
    cells: isl.Set,
    sizes: Sequence[Any],
    text: str,
    array: str,
) -> tuple[Any, ...]:
    """The window's shape: one extent per slot index, a number or a size."""
    mapping = placement.isl_map()
    mapping, cells = _aligned(mapping, cells)
    image = cells.apply(mapping)
    out: list[Any] = []
    for k, slot in enumerate(placement.slots):
        values = image.project_out(
            isl.dim_type.set, k + 1, len(placement.slots) - k - 1
        ).project_out(isl.dim_type.set, 0, k)
        if values.is_empty():
            out.append(1)
            continue
        below = values.intersect(
            isl.Set("{ [v] : v < 0 }").align_params(values.get_space())
        )
        if not below.is_empty():
            raise WindowError(
                f"{text}: the slot {_render(slot)} of {array} is below zero for some "
                "cells; a slot is counted from zero"
            )
        if isinstance(slot, VAR_TYPES) and slot.name in placement.names:
            out.append(sizes[placement.names.index(slot.name)])
            continue
        bounded = _without_params(values)
        if not bounded.is_bounded():
            raise WindowError(
                f"{text}: the slot {_render(slot)} of {array} grows with the sizes, "
                "so the window would not be smaller than the array; keep an axis "
                "whole as its index, or take a remainder by a number"
            )
        out.append(int(bounded.dim_max_val(0).to_python()) + 1)
    return tuple(out)


def _fresh(name: str, taken: set[str]) -> str:
    """``name``, or ``name_`` and so on, apart from every name in ``taken``."""
    while name in taken:
        name += "_"
    taken.add(name)
    return name


_OPENCL_MANGLER_PREFIXES = ("M_", "FLT_", "DBL_", "INT_", "LONG_")


def window_name(array: str, taken: set[str]) -> str:
    """``f_window``: the temporary a window of ``f`` is kept in."""
    stem = f"{array}_window"
    if stem.startswith(_OPENCL_MANGLER_PREFIXES):
        stem = f"w_{stem}"
    return _fresh(stem, set(taken))


def _offset(index: Any, loop: str) -> int | None:
    """``d`` where ``index`` is ``loop + d``, and ``None`` where it is not."""
    free = {node.name for node in _walk(index) if isinstance(node, VAR_TYPES)}
    if not free <= {loop}:
        return None
    try:
        at_zero = eval_expr(index, {loop: 0})
        at_one = eval_expr(index, {loop: 1})
    except Exception:  # noqa: BLE001 - not an expression of the loop alone
        return None
    if not isinstance(at_zero, int) or at_one - at_zero != 1:
        return None
    return int(at_zero)


def register_plan(
    kernel: Any,
    array: str,
    producers: Sequence[str],
    placement: Placement,
    skip: Sequence[str] = (),
    names: Mapping[str, str] | None = None,
) -> tuple[str, int, int] | str:
    """The loop, the first offset and the count of a shift register, or why not."""
    shown = dict(names or {})

    def said(insn_id: str) -> str:
        return shown.get(insn_id, insn_id)

    windowed = [
        (k, slot)
        for k, slot in enumerate(placement.slots)
        if isinstance(slot, REMAINDER_TYPES)
        and isinstance(slot.numerator, VAR_TYPES)
        and slot.numerator.name in placement.names
        and isinstance(slot.denominator, int)
    ]
    if len(placement.slots) != 1 or len(windowed) != 1:
        return (
            f"a shift register keeps a window along one loop, as lambda j: j % 3 "
            f"does, and {placement} is not one"
        )
    (_, slot) = windowed[0]
    axis = placement.names.index(slot.numerator.name)
    modulus = slot.denominator
    entry = kernel.default_entrypoint
    # (instruction, index, whether the access is the instruction's store)
    found: list[tuple[Any, Any, bool]] = []

    from loopy.symbolic import WalkMapper

    def indices_of(expr: Any) -> tuple[Any, ...] | None:
        """The index of ``expr`` if it is a subscript of the array."""
        if (
            isinstance(expr, SUBSCRIPT_TYPES)
            and isinstance(expr.aggregate, VAR_TYPES)
            and expr.aggregate.name == array
        ):
            return expr.index if isinstance(expr.index, tuple) else (expr.index,)
        return None

    class _Reads(WalkMapper):
        def __init__(self, insn: Any) -> None:
            super().__init__()
            self.insn = insn

        def map_subscript(self, expr: Any, *args: Any, **kwargs: Any) -> None:
            index = indices_of(expr)
            if index is not None:
                found.append((self.insn, index, False))
            super().map_subscript(expr, *args, **kwargs)

    for insn in entry.instructions:
        if insn.id in skip:
            continue
        # an instruction stores its assignees and reads everything else in
        # it, the subscripts of what it stores among them
        reads = _Reads(insn)
        for assignee in getattr(insn, "assignees", ()):
            index = indices_of(assignee)
            if index is not None:
                found.append((insn, index, True))
            if isinstance(assignee, SUBSCRIPT_TYPES):
                inner = assignee.index
                for part in inner if isinstance(inner, tuple) else (inner,):
                    reads(part)
        for expr in (getattr(insn, "expression", None), *insn.predicates):
            if expr is not None:
                reads(expr)
    stored_by = set(producers)
    loop: str | None = None
    for producer in producers:
        writes = [
            index for insn, index, stores in found if insn.id == producer and stores
        ]
        if not writes:
            return f"{said(producer)} stores no cell of {array} the kernel can find"
        insn = next(insn for insn, _, _ in found if insn.id == producer)
        loops = sorted(
            name
            for name in insn.within_inames
            if _offset(writes[0][axis], name) is not None
        )
        if len(loops) != 1 or loop not in (None, loops[0]):
            return (
                f"{said(producer)} stores {array} at no index that is a loop plus a "
                "number, which is what a shift register shifts along"
            )
        loop = loops[0]
    assert loop is not None  # there is a producer
    offsets = []
    for insn, index, stores in found:
        offset = _offset(index[axis], loop) if loop in insn.within_inames else None
        if offset is None:
            return (
                f"{said(insn.id)} {'stores' if stores else 'reads'} "
                f"{array}[{', '.join(map(str, index))}], which is not at {loop} "
                "plus a number, so its register would change from step to step"
            )
        offsets.append((stores and insn.id in stored_by, offset))
    newest = max(offset for _, offset in offsets)
    stored = {offset for written, offset in offsets if written}
    if stored != {newest}:
        which = (
            f"{said(producers[0])} stores a cell older than one it reads"
            if len(producers) == 1
            else f"{' and '.join(map(said, producers))} store a cell older than "
            "one they read"
        )
        return f"{which}, and a shift register's newest register is the one stored"
    lowest = min(offset for _, offset in offsets)
    count = newest - lowest + 1
    if count != modulus:
        return (
            f"the accesses span {count} cells of {array} along {loop}, and the "
            f"placement {placement} keeps {modulus}; contract with lambda "
            f"{placement.names[axis]}: {placement.names[axis]} % {count}"
        )
    return loop, lowest, count


def windowed_kernel(
    kernel: Any,
    array: str,
    removed: Sequence[str],
    placement: Placement,
    extents: Sequence[Any],
    name: str,
    space: Any,
    register: tuple[str, int, int] | None = None,
    outer: Sequence[str] = (),
) -> tuple[Any, str | None]:
    """``kernel`` with ``array`` kept in a window, or why loopy could not."""
    import loopy as lp
    from loopy.symbolic import IdentityMapper

    try:
        entry = kernel.default_entrypoint
        old = entry.temporary_variables[array]
        if removed:
            loops = {
                loop
                for insn in entry.instructions
                if insn.id in removed
                for loop in insn.within_inames
            }
            kernel = lp.remove_instructions(kernel, set(removed))
            kernel = lp.remove_unused_inames(kernel, loops)
            entry = kernel.default_entrypoint

        if register is None:

            def slot(index: tuple[Any, ...]) -> tuple[Any, ...]:
                return placement.at(index)

            shape = tuple(extents)
        else:
            loop, lowest, count = register
            axis = placement.names.index(placement.slots[0].numerator.name)

            def slot(index: tuple[Any, ...]) -> tuple[Any, ...]:
                offset = _offset(index[axis], loop)
                assert offset is not None  # register_plan found every one
                return (offset - lowest,)

            shape = (count,)

        class _Window(IdentityMapper):
            def map_subscript(self, expr: Any, *args: Any, **kwargs: Any) -> Any:
                if (
                    isinstance(expr.aggregate, VAR_TYPES)
                    and expr.aggregate.name == array
                ):
                    index = (
                        expr.index if isinstance(expr.index, tuple) else (expr.index,)
                    )
                    index = tuple(self.rec(i, *args, **kwargs) for i in index)
                    from loopty.ir.expr import loopty_to_pymbolic

                    slots = tuple(loopty_to_pymbolic(s) for s in slot(index))
                    return prim.Subscript(
                        prim.Variable(name),
                        slots if len(slots) > 1 else slots[0],
                    )
                return super().map_subscript(expr, *args, **kwargs)

        mapper = _Window()
        instructions = [
            insn.with_transformed_expressions(mapper) for insn in entry.instructions
        ]
        temporaries = {
            key: value
            for key, value in entry.temporary_variables.items()
            if key != array
        }
        temporaries[name] = lp.TemporaryVariable(
            name, old.dtype, shape=shape, address_space=space
        )
        if register is not None:
            loop, _lowest, count = register
            taken = {insn.id for insn in instructions}
            shifts: list[Any] = []
            # zeros before the loop, so that no shift copies a register
            # nothing has set; no read sees them (the definedness fact)
            cleared = []
            for k in range(count):
                clear_id = _fresh(f"{name}_clear_{k}", taken)
                shifts.append(
                    lp.Assignment(
                        prim.Subscript(prim.Variable(name), k),
                        0,
                        id=clear_id,
                        within_inames=frozenset(),
                    )
                )
                cleared.append(clear_id)
            previous: str | None = None
            for k in range(count - 1):
                shift_id = _fresh(f"{name}_shift_{k}", taken)
                shifts.append(
                    lp.Assignment(
                        prim.Subscript(prim.Variable(name), k),
                        prim.Subscript(prim.Variable(name), k + 1),
                        id=shift_id,
                        within_inames=frozenset({*outer, loop}),
                        depends_on=frozenset(cleared)
                        if previous is None
                        else frozenset({previous}),
                    )
                )
                previous = shift_id
            if previous is None:
                # one register: nothing to shift, and the clearing comes first
                previous = cleared[-1]
            if previous is not None:
                touching = []
                for insn in instructions:
                    names = insn.dependency_names() | set(insn.assignee_var_names())
                    if name in names and loop in insn.within_inames:
                        insn = insn.copy(depends_on=insn.depends_on | {previous})
                    touching.append(insn)
                instructions = [*shifts, *touching]
        entry = entry.copy(instructions=instructions, temporary_variables=temporaries)
        kernel = kernel.with_kernel(entry)
    except Exception as exc:  # noqa: BLE001 - loopy's refusals are of many kinds
        return None, (
            f"loopy could not keep {array} in a window: {type(exc).__name__}: {exc}"
        )
    return kernel, None


def describe_cells(cells: int | Any) -> str:
    """``3 cells``, ``a row of n cells``: how many cells a window has, in words."""
    return f"{cells} cell{'s' if cells != 1 else ''}"


def window_cells(extents: Sequence[Any]) -> Any:
    """The number of cells of a window of ``extents``, a number or a term."""
    total: Any = 1
    for extent in extents:
        total = (
            total * extent if not (isinstance(total, int) and total == 1) else extent
        )
    return total


def statement_text(array: str, placement: Placement, extents: Sequence[Any]) -> str:
    """``f kept in 3 cells, f[j] in slot j % 3``: the window, in plain words."""
    cells = window_cells(extents)
    cell = f"{array}[{', '.join(placement.names)}]"
    return (
        f"{array} kept in {describe_cells(cells)}, {cell} in slot "
        f"{placement.slot_text()}"
    )
