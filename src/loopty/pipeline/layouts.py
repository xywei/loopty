"""Leaving out a stage that only copies an array into another layout.

Let a stage copy ``a`` to ``b``, cell by cell. isl finds the map from the cells of
``a`` to those of ``b``. If the map is one for one, and nobody but the copy needs
``a``, then the stage that writes ``a[h]`` can write ``b[map(h)]`` at once. Every
access of the new kernel is compared with the map applied to the old access.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import islpy as isl
import pymbolic.primitives as prim
from lanky.terms import FloorDiv, Remainder, Var

from loopty.ir.term import ArrType
from loopty.pipeline.stage_rewrites import label, source_term, with_stages, with_term

if TYPE_CHECKING:
    from loopty.ir.term import Stmt, Term
    from loopty.pipeline.arena import Pipeline, _FlatStage
from loopty.ir.expr import SUBSCRIPT_TYPES

__all__ = ["propagate"]

_PARAM, _IN, _OUT = isl.dim_type.param, isl.dim_type.in_, isl.dim_type.out


class _Needed(Exception):
    """Why the copy has to stay; the text is for the caller."""


@dataclass(frozen=True)
class _Copy:
    """A stage that copies ``old`` to ``new``, and may fill the rest with zeros."""

    flat: _FlatStage
    old: str
    new: str
    #: From the cells of ``old`` to the cells of ``new``, with the stage's sizes.
    cells: isl.Map
    #: The cells of ``new`` that are set to zero.
    zeros: isl.Set
    old_type: ArrType
    type: ArrType


# {{{ relations


def _related(found: isl.Map | None, more: isl.Map) -> isl.Map:
    return more if found is None else found.union(more.align_params(found.get_space()))


def _in_sizes(cells: Any, names: Mapping[str, str]) -> Any:
    """A map or a set with its sizes under other names, or given a number."""
    count = cells.dim(_PARAM)
    old = [cells.get_dim_name(_PARAM, at) for at in range(count)]
    for at in range(count):
        cells = cells.set_dim_name(_PARAM, at, f"_was{at}")
    for at, name in enumerate(old):
        new = names.get(name)
        if new is None:
            raise _Needed(f"the size {name} of the copy is not one of the other stage")
        here = cells.find_dim_by_name(_PARAM, f"_was{at}")
        if new.isdigit():
            value = isl.Val(int(new), cells.get_ctx())
            cells = cells.fix_val(_PARAM, here, value).project_out(_PARAM, here, 1)
            continue
        there = cells.find_dim_by_name(_PARAM, new)
        if there < 0:
            cells = cells.set_dim_name(_PARAM, here, new)
        else:  # two sizes of the stage are one size of the pipeline
            cells = cells.equate(_PARAM, here, _PARAM, there)
            cells = cells.project_out(_PARAM, here, 1)
    return cells


def _known_sizes(cells: Any, term: Term, what: str) -> None:
    for at in range(cells.dim(_PARAM)):
        name = cells.get_dim_name(_PARAM, at)
        if name not in term.sizes:
            raise _Needed(f"{what} is at an index that isl cannot follow")


def _used(term: Term, arrays: Collection[str]) -> list[tuple[str, isl.Map]]:
    """Each access of ``arrays``, in order: its kind, and instances to cells."""
    from loopty.ir.flow import footprints

    found = []
    for access in footprints(term):
        if access.array in arrays:
            relation = access.relation
            _known_sizes(relation, term, f"{access.array} in {term.name}")
            found.append((access.kind, relation))
    return found


# }}}


# {{{ the copy


def _is_zero(expr: Any) -> bool:
    return prim.is_constant(expr) and bool(expr == 0)


def _copied(flat: _FlatStage) -> tuple[str, str] | None:
    """The parameters of a kernel that only copies: from which, to which."""
    try:
        term = source_term(flat.stage)
    except TypeError:
        return None
    read, written = set(), set()
    for stmt in term.stmts:
        if stmt.kind != "assign" or stmt.lets:
            return None
        written.add(stmt.assignee.array)
        if _is_zero(stmt.expr):
            continue
        if not isinstance(stmt.expr, SUBSCRIPT_TYPES):
            return None
        read.add(stmt.expr.aggregate.name)
    params = dict(term.params)
    if len(read) != 1 or len(written) != 1 or term.evaluations:
        return None
    (old,), (new,) = read, written
    if not all(isinstance(params.get(name), ArrType) for name in (old, new)):
        return None
    return old, new


def _copy_of(flat: _FlatStage, old: str, new: str) -> _Copy:
    """What the stage copies where, or why it is not one cell for one cell."""
    from loopty.ir.flow import access_relation, cells_text, statement_accesses

    term = source_term(flat.stage)
    params = dict(term.params)
    for name in (old, new):
        if not isinstance(flat.resolved_args[name], str):
            raise _Needed(f"it uses a part of an array, {name}")
    if params[old].dtype != params[new].dtype:
        raise _Needed(f"it stores {old} in another type")
    cells: isl.Map | None = None
    zeros: isl.Set | None = None

    def relation(stmt: Stmt, indices: Sequence[Any]) -> isl.Map:
        found = access_relation(stmt.inames, stmt.domain, indices)
        _known_sizes(found, term, f"a cell of `{stmt.where}`")
        return found

    for stmt in term.stmts:
        # The domain has the conditions that isl can state, and not these.
        if stmt.unnarrowed:
            raise _Needed(f"it copies a cell only where `{stmt.unnarrowed[0][0]}`")
        if any(
            a[0] not in (old, new) or (a[0] == new) != (a[2] == "write")
            for a in statement_accesses(stmt, term)
        ):
            raise _Needed("it reads another array")
        to = relation(stmt, stmt.assignee.indices)
        if _is_zero(stmt.expr):
            zeros = to.range() if zeros is None else zeros.union(to.range())
            continue
        index = stmt.expr.index
        index = index if isinstance(index, tuple) else (index,)
        cells = _related(cells, relation(stmt, index).reverse().apply_range(to))
    assert cells is not None
    cells = cells.coalesce()
    if zeros is None:
        zeros = isl.Set.empty(cells.range().get_space())
    first, second = flat.resolved_args[old], flat.resolved_args[new]
    if first == second:
        raise _Needed(f"it moves the cells of {first} inside of {first}")
    if not cells.is_single_valued():
        raise _Needed(f"it copies a cell of {first} to more than one of {second}")
    if not cells.is_injective():
        raise _Needed(f"it copies two cells of {first} to one of {second}")
    zeros = zeros.align_params(cells.range().get_space())
    both = cells.range().align_params(zeros.get_space()).intersect(zeros)
    if not both.is_empty():
        raise _Needed(
            f"it writes {cells_text(both, second)} twice, once a zero; write the "
            "zeros only where nothing is copied"
        )
    return _Copy(flat, first, second, cells, zeros.coalesce(), params[old], params[new])


def _index_functions(copy: _Copy) -> list[Any]:
    """Each index of ``new``, as an expression in ``_0, _1, ...``, those of ``old``."""
    from loopty.ir.flow import access_relation
    from loopty.verify.isl_bridge import pw_aff_to_expr

    cells = copy.cells
    names = [f"_{at}" for at in range(cells.dim(_IN))]
    domain = cells.domain()
    for at, name in enumerate(names):
        domain = domain.set_dim_name(isl.dim_type.set, at, name)
        cells = cells.set_dim_name(_IN, at, name)
    inner = [Var(name) for name in names]
    tiles = [size for size in copy.type.axes if isinstance(size, int) and size > 1]
    simple = [
        *inner,
        *(form(name, size) for name in inner for size in tiles
          for form in (FloorDiv, Remainder)),
    ]
    found = []
    for axis in range(cells.dim(_OUT)):
        rest = cells.project_out(_OUT, axis + 1, cells.dim(_OUT) - axis - 1)
        wanted = rest.project_out(_OUT, 0, axis)
        for expr in simple:
            if access_relation(names, domain, (expr,)).is_equal(wanted):
                break
        else:
            pieces = isl.PwMultiAff.from_map(wanted).coalesce().get_pw_aff(0)
            if pieces.n_piece() > 1:
                pieces = pieces.gist(domain.align_params(pieces.get_space().params()))
            if pieces.n_piece() != 1:
                raise _Needed(
                    f"no one formula says where in {copy.new} a cell of {copy.old} is"
                )
            from loopty.ir.expr import loopty_from_pymbolic

            expr = loopty_from_pymbolic(pw_aff_to_expr(pieces, int_ok=True))
        found.append(expr)
    return found


# }}}


# {{{ who agrees


def _where(flat: _FlatStage) -> str:
    return f"{flat.stage.name or flat.term.name}"


def _parameters(flat: _FlatStage, buffer: str) -> frozenset[str]:
    """The stage's names for a buffer, which it has to use as a whole."""
    from loopty.pipeline.arena import _binding_target

    names = {
        name for name, given in flat.resolved_args.items()
        if _binding_target(given)[0] == buffer
        and (name in dict(flat.term.params))
    }
    for name in names:
        if not isinstance(flat.resolved_args[name], str):
            raise _Needed(f"{_where(flat)} uses a part of {buffer}")
    return frozenset(names)


def _writers(pipeline: Pipeline, copy: _Copy) -> list[_FlatStage]:
    """The stages that write the old array, once everyone agrees to the new one."""
    stages, at = pipeline._flat_stages, copy.flat.index
    stack = copy.flat.loop_stack
    old, new = copy.old, copy.new
    writers = [flat for flat in stages if old in flat.written_buffers]
    if not writers:
        raise _Needed(f"no stage writes {old}")
    for flat in stages:
        if old in flat.read_buffers and flat not in writers and flat.index != at:
            raise _Needed(f"{_where(flat)} reads {old} in the old layout")
        if new in flat.written_buffers and flat.index != at:
            raise _Needed(f"{_where(flat)} writes {new} too")
    for flat in writers:
        if flat.index > at or flat.loop_stack[:len(stack)] != stack:
            raise _Needed(f"{_where(flat)} does not run before it, in the same loops")
        if new in flat.read_buffers:
            raise _Needed(f"{_where(flat)} reads {new} while it writes {old}")
    for flat in stages[writers[0].index:at]:
        if new in flat.read_buffers:
            raise _Needed(
                f"{_where(flat)} reads {new} before the copy, as it was before"
            )
    return writers


def _own_sizes(pipeline: Pipeline, copy: _Copy, flat: _FlatStage) -> dict[str, str]:
    """The sizes of the copy under the names that another stage has for them."""
    theirs = {
        outer: own for own, outer in pipeline._stage_size_maps[flat.index].items()
    }
    mine = pipeline._stage_size_maps[copy.flat.index]
    return {
        own: outer if outer.isdigit() else theirs[outer]
        for own, outer in mine.items() if outer.isdigit() or outer in theirs
    }


def _cells_used(
    pipeline: Pipeline, copy: _Copy, flat: _FlatStage, buffer: str, writes: bool
) -> isl.Set | None:
    """The cells of ``buffer`` that a stage reads or writes, in the copy's sizes.

    Of the writes only those that surely happen: a condition on a value may not hold.
    """
    used = None
    mine = pipeline._stage_size_maps[copy.flat.index]
    names = {outer: own for own, outer in mine.items()}
    names = {
        own: outer if outer.isdigit() else names[outer]
        for own, outer in pipeline._stage_size_maps[flat.index].items()
        if outer.isdigit() or outer in names
    }
    term = flat.term
    if writes:
        sure = tuple(stmt for stmt in term.stmts if not stmt.unnarrowed)
        term = replace(term, stmts=sure)
    for kind, relation in _used(term, _parameters(flat, buffer)):
        if (kind != "read") == writes:
            cells = _in_sizes(relation.range(), names)
            used = cells if used is None else used.union(cells)
    return used


def _need_zeros(pipeline: Pipeline, copy: _Copy) -> bool:
    """Whether a stage may read one of the zeros that the copy writes."""
    if copy.zeros.is_empty():
        return False
    for flat in pipeline._flat_stages:
        if copy.new not in flat.read_buffers:
            continue
        try:
            used = _cells_used(pipeline, copy, flat, copy.new, writes=False)
        except _Needed:
            return True
        if used is None or not used.intersect(copy.zeros).is_empty():
            return True
    return False


def _output_is_filled(
    pipeline: Pipeline, copy: _Copy, writers: Sequence[_FlatStage]
) -> None:
    """Refuse where the caller would see that nobody copies into an output."""
    from loopty.ir.flow import cells_text

    if not copy.zeros.is_empty():
        raise _Needed(
            f"it sets cells of {copy.new} to zero, and {copy.new} is an output"
        )
    if pipeline.buffer_specs[copy.old].zero_init:
        raise _Needed(f"{copy.old} starts as zeros, and {copy.new} is an output")
    left = copy.cells.domain()
    for flat in writers:
        if flat.loop_stack != copy.flat.loop_stack:
            continue  # the loop may have no round
        cells = _cells_used(pipeline, copy, flat, copy.old, writes=True)
        if cells is not None:
            left = left.subtract(cells)
    if not left.is_empty():
        for at in range(left.dim(isl.dim_type.set)):
            left = left.set_dim_name(isl.dim_type.set, at, f"i{at}")
        raise _Needed(
            f"no stage surely writes {cells_text(left.coalesce(), copy.old)}, and "
            f"{copy.new} is an output"
        )


# }}}


# {{{ the new kernels


def _rewritten(
    copy: _Copy, term: Term, names: Collection[str], sizes: Mapping[str, str],
    functions: Sequence[Any],
) -> Term:
    """``term``, which writes ``old`` as ``names``, writing ``new`` instead."""
    from loopty.ir.compose import rename_expr
    from loopty.ir.layout import _map_term_expr
    from loopty.schedule.rewrites import _equal_index

    given = {
        own: int(outer) if outer.isdigit() else Var(outer)
        for own, outer in sizes.items()
    }

    def filled(expr: Any, values: Mapping[str, Any]) -> Any:
        return expr if isinstance(expr, int) else rename_expr(expr, {}, values)

    def moved(index: Any) -> tuple[Any, ...]:
        index = index if isinstance(index, tuple) else (index,)
        inner = {f"_{at}": value for at, value in enumerate(index)}
        return tuple(filled(expr, {**given, **inner}) for expr in functions)

    def subscript(mapper: Any, node: prim.Subscript) -> Any:
        index = mapper.rec(node.index)
        if getattr(node.aggregate, "name", None) in names:
            return type(node)(node.aggregate, moved(index))
        return type(node)(node.aggregate, index)

    def changed(stmt: Stmt) -> Stmt:
        to = stmt.assignee
        if to.array in names:
            to = replace(to, indices=moved(to.indices))
        return replace(stmt, assignee=to, expr=_map_term_expr(stmt.expr, subscript))

    others = (
        term.evaluations, term.post,
        *((s.guard, s.path, s.lets, s.assignee.indices) for s in term.stmts),
    )
    for name in names:
        axes = dict(term.params)[name].axes
        if len(axes) != len(copy.old_type.axes) or not all(
            _equal_index(filled(mine, given), theirs)
            for mine, theirs in zip(copy.old_type.axes, axes, strict=True)
        ):
            raise _Needed(f"{term.name} gives {copy.old} another shape")
    text = repr(others)
    if any(f"'{name}'" in text for name in names):
        raise _Needed(f"a condition or a claim of {term.name} reads {copy.old}")
    axes = tuple(
        filled(size, given) for size in copy.type.axes
    )
    return replace(
        term,
        stmts=tuple(changed(stmt) for stmt in term.stmts),
        params=tuple(
            (name, replace(copy.type, axes=axes) if name in names else typ)
            for name, typ in term.params
        ),
    )


def _check(
    copy: _Copy, old: Term, new: Term, names: Collection[str], sizes: Mapping[str, str]
) -> None:
    """Refuse ``new`` unless each access is the map applied to the old access."""
    from loopty.ir.flow import _sampled

    cells = _in_sizes(copy.cells, sizes)
    was, now = _used(old, names), _used(new, names)
    if [kind for kind, _ in was] != [kind for kind, _ in now]:
        raise _Needed(f"{old.name} has other accesses after the change")
    for (_kind, before), (_kind2, after) in zip(was, now, strict=True):
        outside = before.range().subtract(cells.domain())
        if not outside.is_empty():
            cell, at = _sampled(outside)
            sizes = ", ".join(f"{name} = {size}" for name, size in at)
            raise _Needed(
                f"{old.name} uses {copy.old}[{', '.join(map(str, cell))}], which it "
                f"does not copy{', for ' + sizes if sizes else ''}"
            )
        if not before.apply_range(cells).is_equal(after):
            raise _Needed(f"{old.name} would write other cells of {copy.new}")


def _without(pipeline: Pipeline, copy: _Copy) -> Pipeline:
    """The pipeline without the copy."""
    if copy.old in pipeline.outputs:
        raise _Needed(f"{copy.old} is an output")
    if copy.old in pipeline.inputs:
        raise _Needed(f"{copy.old} is an input, which the caller fills in that layout")
    writers = _writers(pipeline, copy)
    if copy.new in pipeline.outputs:
        _output_is_filled(pipeline, copy, writers)
    functions = _index_functions(copy)
    stages: dict[int, Any] = {copy.flat.index: None}
    for flat in writers:
        names = _parameters(flat, copy.old)
        sizes = _own_sizes(pipeline, copy, flat)
        old = source_term(flat.stage)
        new = _rewritten(copy, old, names, sizes, functions)
        _check(copy, old, new, names, sizes)
        stage = with_term(flat.stage, new, "propagate_layouts")
        stages[flat.index] = replace(
            stage, args={**stage.args, **dict.fromkeys(names, copy.new)}
        )
    buffers = {
        name: spec for name, spec in pipeline._scratch_specs.items()
        if name != copy.old
    }
    if copy.new in buffers and (
        pipeline.buffer_specs[copy.old].zero_init or _need_zeros(pipeline, copy)
    ):
        buffers[copy.new] = replace(buffers[copy.new], zero_init=True)
    return with_stages(pipeline, stages, buffers=buffers)


# }}}


def propagate(pipeline: Pipeline, *, stages: Sequence[str] | None = None) -> Pipeline:
    """See :meth:`loopty.Pipeline.propagate_layouts`."""
    from loopty.schedule.helpers import IllegalCast

    def candidates(of: Pipeline) -> list[tuple[_FlatStage, tuple[str, str]]]:
        found = [(flat, _copied(flat)) for flat in of._flat_stages]
        made = set().union(*(flat.written_buffers for flat in of._flat_stages))
        return [
            (flat, names) for flat, names in found
            if names is not None and (
                label(flat.stage) in stages if stages is not None
                # A copy of an input has no producer that could write it otherwise.
                else flat.read_buffers <= made
            )
        ]

    if stages is not None:
        wrong = sorted(set(stages) - {label(f.stage) for f, _ in candidates(pipeline)})
        if wrong:
            raise ValueError(
                f"{pipeline.name} has no stage {wrong[0]!r} that only copies an array"
            )
    out = pipeline
    while found := candidates(out):
        flat, (old, new) = found[0]
        try:
            out = _without(out, _copy_of(flat, old, new))
        except _Needed as why:
            others = [label(f.stage) for f, _ in found[1:]]
            raise IllegalCast(
                f"propagate_layouts cannot leave out {label(flat.stage)}: {why}",
                fix=f"Pass stages={others!r} to leave out the others only." if others
                else "Keep the stage, or change the one that is named.",
            ) from None
    return out
