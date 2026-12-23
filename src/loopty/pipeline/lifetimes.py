"""How long each scratch buffer of a :class:`~loopty.pipeline.Pipeline` is in use.

Two buffers may have the same bytes only if neither holds a value that is still
read while the other is in use. The first and the last stage that touch a buffer
do not say that: a value can also come from the zeros the buffer starts with, or
from the round before of a :class:`~loopty.pipeline.LoopStage`. This module asks
isl which cells a read can find unwritten, at the start of the pipeline and at the
start of a round. Where isl cannot say, the read counts as one of these.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import islpy as isl

if TYPE_CHECKING:
    from loopty.pipeline.arena import LoopStage, Pipeline, Stage, _FlatStage

__all__ = ["buffer_lifetimes"]

_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
#: What isl reads as C does. A division is not in it: C rounds and isl does not.
_AFFINE = re.compile(r"[A-Za-z0-9_+\-*() ]+")
_PARAM = isl.dim_type.param


class _Unknown(ValueError):
    """isl cannot state something a lifetime needs."""


# {{{ what one stage does to one parameter


@dataclass(frozen=True)
class _Cells:
    """The cells of one parameter: surely written, all of them or not, and read
    before the stage itself writes them. ``None`` is a set isl cannot state."""

    written: isl.Set | None = None
    everything: bool = False
    read: bool = False
    exposed: isl.Set | None = None


def _aligned(first: Any, second: Any) -> tuple[Any, Any]:
    first = first.align_params(second.get_space().params())
    return first, second.align_params(first.get_space().params())


def _union(first: isl.Set, second: isl.Set) -> isl.Set:
    a, b = _aligned(first, second)
    return a.union(b).coalesce()


def _minus(first: isl.Set, second: isl.Set) -> isl.Set:
    a, b = _aligned(first, second)
    return a.subtract(b).coalesce()


def _stage_cells(term: Any) -> dict[str, _Cells]:
    """What ``term`` does to each of its array parameters."""
    cached = term.__dict__.get("_pipeline_cells")
    if cached is not None:
        return cached
    from loopty.ir.term import ArrType

    out = {
        name: _parameter_cells(term, name, typ)
        for name, typ in term.params
        if isinstance(typ, ArrType)
    }
    term.__dict__["_pipeline_cells"] = out
    return out


def _parameter_cells(term: Any, name: str, typ: Any) -> _Cells:
    from loopty.ir import flow

    prints = [p for p in flow.footprints(term) if p.array == name]
    reads = [p for p in prints if p.kind != "write"]
    writes = [
        p
        for p in prints
        if p.touches_memory and _always_writes(term, term.stmts[p.index], name)
    ]
    if typ.domain is not None or any(typ.ragged):
        return _Cells(read=bool(reads))
    try:
        box = flow.assume_sizes(flow.cell_set(typ))
        written = box.subtract(box)
        for print_ in writes:
            written = _union(written, print_.relation.range())
        a, b = _aligned(box, written)
        everything = bool(a.is_subset(b))
        if not reads:
            return _Cells(written, everything)
        exposed = box.subtract(box)
        seen: isl.Map | None = None
        if writes:
            earlier = flow.program_order(term).reverse()
            for print_ in writes:
                a, b = _aligned(earlier, print_.relation)
                found = a.apply_range(b)
                if seen is not None:
                    a, b = _aligned(seen, found)
                    found = a.union(b)
                seen = found
        for print_ in reads:
            cells = print_.relation
            if seen is not None:
                a, b = _aligned(cells, seen)
                cells = a.subtract(b)
            exposed = _union(exposed, cells.range())
        a, b = _aligned(exposed, box)
        return _Cells(written, everything, True, a.intersect(b).coalesce())
    except (isl.Error, ValueError):
        return _Cells(read=bool(reads))


def _always_writes(term: Any, stmt: Any, name: str) -> bool:
    """Whether isl's cells of a write are cells it surely stores."""
    from loopty.ir import flow

    if stmt.unnarrowed or flow.fiber_parameters(term, stmt.domain):
        return False
    try:
        for index in stmt.assignee.indices:
            flow.expr_text(index, None, None)
    except flow.NonAffine:
        return False
    return stmt.assignee.array == name


# }}}


# {{{ the cells of a buffer that a stage's parameter is


@dataclass(frozen=True)
class _Names:
    """What a name in the generated C is in isl: a loop's variable, or a size."""

    loops: Mapping[str, str]

    def text(self, source: Any) -> str:
        text = str(source)
        if not _AFFINE.fullmatch(text):
            raise _Unknown(text)
        return _NAME.sub(lambda m: self.loops.get(m[0], f"g_{m[0]}"), text)

    def normal(self, source: Any) -> str:
        """A text that is the same for two sources that are equal to isl."""
        text = str(source)
        try:
            text = self.text(source)
            names = sorted(set(_NAME.findall(text)))
            found = isl.PwAff(f"[{', '.join(names)}] -> {{ [({text})] }}")
            if found.is_cst():
                value = found.max_val()
                return str(value)
            return str(found.coalesce())
        except (isl.Error, _Unknown):
            return _NAME.sub(lambda m: self.loops.get(m[0], f"g_{m[0]}"), str(source))


def _with_equal(cells: isl.Set, values: Mapping[str, str]) -> isl.Set:
    """``cells`` with each parameter replaced by the text ``values`` has for it."""
    names = cells.get_var_names(_PARAM)
    fresh = [f"_own{k}" for k in range(len(names))]
    for position, name in enumerate(fresh):
        cells = cells.set_dim_name(_PARAM, position, name)
    if not names:
        return cells
    try:
        texts = [values[name] for name in names]
    except KeyError as error:
        raise _Unknown(str(error)) from error
    used = sorted({name for text in texts for name in _NAME.findall(text)})
    equal = " and ".join(
        f"{own} = ({text})" for own, text in zip(fresh, texts, strict=True)
    )
    a, b = _aligned(
        cells,
        isl.Set(f"[{', '.join([*fresh, *used])}] -> {{ : {equal} }}").params(),
    )
    cells = a.intersect_params(b)
    for own in fresh:
        cells = cells.project_out(_PARAM, cells.find_dim_by_name(_PARAM, own), 1)
    return cells.coalesce()


def _box(dims: Sequence[str]) -> isl.Set:
    """The cells of an array whose axes have the lengths ``dims``."""
    names = sorted({name for dim in dims for name in _NAME.findall(dim)})
    cells = [f"c{k}" for k in range(len(dims))]
    inside = " and ".join(
        f"0 <= {cell} < ({dim})" for cell, dim in zip(cells, dims, strict=True)
    )
    return isl.Set(
        f"[{', '.join(names)}] -> {{ [{', '.join(cells)}] : {inside or 'true'} }}"
    )


@dataclass(frozen=True)
class _View:
    """Where in its buffer the cells of a stage's parameter are.

    ``key`` is the same for two views that are the same cells. ``frame`` names the
    coordinates ``lift`` takes the parameter's cells to: ``"flat"``, the place in
    memory, or ``"cell"``, the buffer's own subscripts.
    """

    whole: bool
    key: tuple[str, ...] | None = None
    frame: str | None = None
    lift: str = ""


def _int(text: str) -> int | None:
    return int(text) if text.isdigit() else None


def _strides(dims: Sequence[str]) -> list[int] | None:
    if not dims:
        return []
    out = [1]
    for dim in reversed(dims[1:]):
        size = _int(dim)
        if size is None:
            return None
        out.append(out[-1] * size)
    return out[::-1]


def _view(pipeline: Pipeline, flat: _FlatStage, pname: str, names: _Names) -> _View:
    from loopty.pipeline.arena import (
        IndexView,
        ReshapeView,
        _resolve_binding_c_offset,
        _shape_expr_to_c,
        _subst_c_expr,
    )

    binding = flat.resolved_args[pname]
    smap = pipeline._stage_size_maps[flat.index]
    typ = dict(flat.term.params)[pname]
    try:
        buffer, offset, _ = _resolve_binding_c_offset(
            binding, pipeline._buffer_shapes, smap
        )
    except ValueError:
        return _View(whole=False)
    offset = offset or "0"
    bracketed = {k: v if v.isalnum() else f"({v})" for k, v in smap.items()}
    dims = [names.normal(_shape_expr_to_c(axis, bracketed)) for axis in typ.axes]
    own = [
        names.normal(_shape_expr_to_c(axis, {}))
        for axis in pipeline._buffer_shapes.get(buffer or "", ())
    ]
    whole = isinstance(binding, ReshapeView) or (
        names.normal(offset) == "0" and dims == own
    )
    key = (names.normal(offset), *dims)
    cells = [f"c{k}" for k in range(len(dims))]
    source = f"[{', '.join(cells)}]"
    strides = _strides(dims)
    try:
        if strides is not None and _strides(own) is not None:
            places = [f"{s} * {c}" for s, c in zip(strides, cells, strict=True)]
            lift = f"{source} -> [{' + '.join([f'({names.text(offset)})', *places])}]"
            _map(lift)
            return _View(whole, key, "flat", lift)
        if dims == own and names.normal(offset) == "0":
            return _View(whole, key, "cell", f"{source} -> {source}")
        if isinstance(binding, IndexView) and dims == own[1:]:
            row = names.text(f"({_subst_c_expr(str(binding.index), smap)})")
            lift = f"{source} -> [{', '.join([row, *cells])}]"
            _map(lift)
            return _View(whole, key, "cell", lift)
    except (isl.Error, _Unknown):
        pass
    return _View(whole, key)


def _map(lift: str) -> isl.Map:
    inside = set(_NAME.findall(lift.split("]")[0]))
    names = sorted(set(_NAME.findall(lift)) - inside)
    return isl.Map(f"[{', '.join(names)}] -> {{ {lift} }}")


# }}}


# {{{ what a stretch of the pipeline does to one buffer


@dataclass(frozen=True)
class _Read:
    """Cells that a stretch of the pipeline reads as it found them."""

    key: tuple[str, ...] | None
    frame: str | None
    cells: isl.Set | None


@dataclass
class _Effect:
    """What a stretch surely writes, and what it reads before writing it."""

    everything: bool = False
    keys: set[tuple[str, ...]] = field(default_factory=set)
    written: dict[str, isl.Set] = field(default_factory=dict)
    reads: list[_Read] = field(default_factory=list)


class _Lifetime:
    """The reads of one buffer that find what no earlier stage of theirs wrote."""

    def __init__(self, pipeline: Pipeline, buffer: str) -> None:
        self.pipeline = pipeline
        self.buffer = buffer
        self.zeros = pipeline._scratch_specs[buffer].zero_init
        self.index = 0
        #: The first and last stage of each loop that uses the buffer, and whether
        #: a round of it reads what an earlier round left.
        self.spans: list[tuple[int, int, bool]] = []
        self.loops = 0
        self.boxes = self._boxes()
        self.exposed = bool(self.of(pipeline.stages, {}).reads)

    def _boxes(self) -> dict[str, isl.Set]:
        from loopty.pipeline.arena import _shape_expr_to_c

        names = _Names({})
        out: dict[str, isl.Set] = {}
        shape = self.pipeline._buffer_shapes.get(self.buffer, ())
        dims = [names.normal(_shape_expr_to_c(axis, {})) for axis in shape]
        try:
            texts = [names.text(_shape_expr_to_c(axis, {})) for axis in shape]
            out["cell"] = _box(texts)
            strides = _strides(dims)
            if strides is not None and dims:
                out["flat"] = _box([f"{strides[0]} * ({texts[0]})"])
        except (isl.Error, _Unknown):
            pass
        return out

    def of(self, nodes: Sequence[Stage | LoopStage], loops: dict[str, str]) -> _Effect:
        from loopty.pipeline.arena import LoopStage

        out = _Effect()
        for node in nodes:
            if isinstance(node, LoopStage):
                self._then(out, self._loop(node, loops))
            else:
                flat = self.pipeline._flat_stages[self.index]
                self.index += 1
                self._then(out, self._stage(flat, _Names(loops)))
        return out

    def _then(self, out: _Effect, after: _Effect) -> None:
        """Make ``out`` the effect of ``out`` and then ``after``."""
        for read in after.reads:
            left = self._left(read, out)
            if left is not None:
                out.reads.append(left)
        out.everything = out.everything or after.everything
        out.keys |= after.keys
        for frame, cells in after.written.items():
            have = out.written.get(frame)
            out.written[frame] = cells if have is None else _union(have, cells)
        self._fill(out)

    def _fill(self, effect: _Effect) -> None:
        for frame, cells in effect.written.items():
            if not effect.everything and frame in self.boxes:
                a, b = _aligned(self.boxes[frame], cells)
                effect.everything = bool(a.is_subset(b))

    def _left(self, read: _Read, before: _Effect) -> _Read | None:
        """What of ``read`` ``before`` does not write."""
        if before.everything or (read.key is not None and read.key in before.keys):
            return None
        if read.cells is None or read.frame is None:
            return read
        cells = read.cells
        if read.frame in before.written:
            cells = _minus(cells, before.written[read.frame])
        return None if cells.is_empty() else _Read(read.key, read.frame, cells)

    def _uses(self, flat: _FlatStage) -> bool:
        return self.buffer in flat.read_buffers or self.buffer in flat.written_buffers

    def _stage(self, flat: _FlatStage, names: _Names) -> _Effect:
        from loopty.pipeline.arena import _binding_target

        out = _Effect()
        if not self._uses(flat):
            return out
        of_term = _stage_cells(flat.term)
        values = self._values(flat, names)
        for pname, cells in of_term.items():
            if _binding_target(flat.resolved_args[pname])[0] != self.buffer:
                continue
            view = _view(self.pipeline, flat, pname, names)
            if cells.read:
                exposed = self._lifted(cells.exposed, view, values)
                if exposed is None or not exposed.is_empty():
                    out.reads.append(_Read(view.key, view.frame, exposed))
            if cells.everything:
                out.everything = out.everything or view.whole
                if view.key is not None:
                    out.keys.add(view.key)
            written = self._lifted(cells.written, view, values)
            if written is not None:
                assert view.frame is not None
                have = out.written.get(view.frame)
                out.written[view.frame] = (
                    written if have is None else _union(have, written)
                )
        self._fill(out)
        return out

    def _values(self, flat: _FlatStage, names: _Names) -> dict[str, str]:
        """What each size and scalar of the stage is, for :func:`_with_equal`."""
        from loopty.ir.term import ArrType
        from loopty.pipeline.arena import _binding_target

        out: dict[str, str] = {}
        sizes = self.pipeline._stage_size_maps[flat.index]
        for name, text in sizes.items():
            try:
                out[name] = names.text(text)
            except _Unknown:
                pass
        for name, typ in flat.term.params:
            if isinstance(typ, ArrType):
                continue
            target, offset, literal = _binding_target(flat.resolved_args[name])
            text = str(literal) if target is None else target
            if offset is not None:
                text = f"{text} + ({offset})"
            try:
                out[name] = names.text(text)
            except _Unknown:
                pass
        return out

    def _lifted(
        self, cells: isl.Set | None, view: _View, values: Mapping[str, str]
    ) -> isl.Set | None:
        if cells is None or view.frame is None:
            return None
        try:
            cells = _with_equal(cells, values)
            a, b = _aligned(cells, _map(view.lift))
            return a.apply(b).coalesce()
        except (isl.Error, _Unknown):
            return None

    def _loop(self, loop: LoopStage, loops: dict[str, str]) -> _Effect:
        k = f"l{self.loops}_{loop.var}"
        self.loops += 1
        first = self.index
        body = self.of(loop.stages, {**loops, loop.var: k})
        if any(map(self._uses, self.pipeline._flat_stages[first : self.index])):
            self.spans.append((first, self.index - 1, bool(body.reads)))
        out = _Effect()
        literal = loop.count if isinstance(loop.count, int) else None
        if literal is not None and literal <= 0:
            return out
        try:
            count = _Names(loops).text(loop.count)
            names = sorted({k, *_NAME.findall(count)})
            head = f"[{', '.join(names)}] -> "
            rounds = isl.Set(f"{head}{{ : 0 <= {k} < ({count}) }}").params()
            none = isl.Set(f"{head}{{ : ({count}) <= 0 }}").params()
            none = none.project_out(_PARAM, none.find_dim_by_name(_PARAM, k), 1)
        except (isl.Error, _Unknown):
            rounds = isl.Set(f"[{k}] -> {{ : {k} = 0 }}").params()
            none = None

        # A loop of no rounds leaves the buffer as it was. Its zeros are then
        # what is read after it; without them there is nothing to be right about.
        runs = literal is not None or not self.zeros
        out.everything = body.everything and runs
        if runs:
            out.keys = {key for key in body.keys if not _mentions(key, k)}
        for frame, cells in body.written.items():
            if none is None and self.zeros:
                continue
            done = _over(cells, rounds, k)
            if none is not None and not self.zeros:
                universe = isl.Set.universe(done.get_space())
                a, b = _aligned(universe, none)
                done = _union(done, a.intersect_params(b))
            out.written[frame] = done
        for read in body.reads:
            left = self._entering(read, body, rounds if none is not None else None, k)
            if left is not None:
                out.reads.append(left)
        return out

    def _entering(
        self, read: _Read, body: _Effect, rounds: isl.Set | None, k: str
    ) -> _Read | None:
        """What of a round's ``read`` no round before it wrote."""
        key = None if read.key is None or _mentions(read.key, k) else read.key
        if read.cells is None or read.frame is None:
            return _Read(key, read.frame, None)
        if rounds is None:
            rounds = isl.Set(f"[{k}] -> {{ : 0 <= {k} }}").params()
        cells = read.cells
        written = body.written.get(read.frame)
        if body.everything:
            first = isl.Set(f"[{k}] -> {{ : {k} = 0 }}").params()
            a, b = _aligned(cells, first)
            cells = a.intersect_params(b)
        elif written is not None and k in written.get_var_names(_PARAM):
            other = f"{k}_before"
            earlier = written.set_dim_name(
                _PARAM, written.find_dim_by_name(_PARAM, k), other
            )
            cells = _minus(
                cells,
                _over(
                    earlier,
                    isl.Set(f"[{k}, {other}] -> {{ : 0 <= {other} < {k} }}").params(),
                    other,
                ),
            )
        cells = _over(cells, rounds, k)
        return None if cells.is_empty() else _Read(key, read.frame, cells)


def _mentions(key: Sequence[str], name: str) -> bool:
    return any(name in _NAME.findall(part) for part in key)


def _over(cells: isl.Set, where: isl.Set, name: str) -> isl.Set:
    """The cells for any value ``where`` allows the parameter ``name``."""
    a, b = _aligned(cells, where)
    cells = a.intersect_params(b)
    return cells.project_out(
        _PARAM, cells.find_dim_by_name(_PARAM, name), 1
    ).coalesce()


# }}}


def buffer_lifetimes(pipeline: Pipeline) -> dict[str, tuple[int, int]]:
    """The first and the last stage at which each scratch buffer is in use.

    - From the first stage that touches the buffer to the last one.
    - A buffer that starts as zeros is in use from the start of the pipeline, if a
      stage may read one of the zeros.
    - A buffer that a round of a loop reads as an earlier round left it is in use
      for the whole loop. So is one that is also used outside the loop.
    - A buffer without zeros that a stage may read before anything is written to it
      shares with no other buffer.
    """
    last = len(pipeline._flat_stages) - 1
    out: dict[str, tuple[int, int]] = {}
    for name in pipeline._scratch_specs:
        touched = [
            flat
            for flat in pipeline._flat_stages
            if name in flat.read_buffers or name in flat.written_buffers
        ]
        if not touched:
            out[name] = (0, 0)
            continue
        start, end = touched[0].index, touched[-1].index
        found = _Lifetime(pipeline, name)
        if found.exposed:
            start = 0
            if not pipeline._scratch_specs[name].zero_init:
                end = last
        changed = True
        while changed:
            changed = False
            for first, final, carried in found.spans:
                if not carried and first <= start and end <= final:
                    continue
                wider = min(start, first), max(end, final)
                changed = changed or wider != (start, end)
                start, end = wider
        out[name] = (start, end)
    return out
