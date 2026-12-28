"""Write finite TLA+ models of Loopty's own plans, for ``Steps.tla``.

Each function takes the plan object that Loopty made, at given sizes, and gives
back a :class:`Model`: the steps of the plan, which steps each one waits for, and
the cells it reads and writes. The values a step must find come from a reference
run of the same program in which every array has memory of its own.

``python verified/plan_models.py DIRECTORY`` writes the models that CI checks.
"""

from __future__ import annotations

import itertools
import math
import re
import shutil
import sys
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import islpy as isl
import numpy as np

from loopty import Arr
from loopty.ir.contract import native_storage
from loopty.ir.expr import SUBSCRIPT_TYPES
from loopty.ir.interpret import interpret
from loopty.ir.term import ArrType
from loopty.ir.trace import accesses_in
from loopty.pipeline.out_of_core import ChunkPartition, ChunkSpec, OutOfCoreStream
from loopty.pipeline.slicing import eval_dim_expr
from loopty.verify.execution_evidence import _linearized
from loopty.verify.named import as_isl_set

HERE = Path(__file__).resolve().parent
SAFETY = "SPECIFICATION Spec\nINVARIANTS RightReads NoRace\n"
PROGRESS = "SPECIFICATION Spec\nPROPERTY Finishes\n"

Pairs = frozenset[tuple[str, str]]


class CannotModel(ValueError):
    """The plan has something in it that these models do not say."""


# {{{ steps


@dataclass(frozen=True)
class Step:
    """One step: what it waits for, and the cells it touches."""

    name: str
    after: frozenset[int] = frozenset()
    reads: Pairs = frozenset()
    writes: Pairs = frozenset()
    copies: Pairs = frozenset()


@dataclass(frozen=True)
class Model:
    """The steps of one plan at one size. Step ``k`` is ``steps[k - 1]``."""

    name: str
    about: str
    steps: tuple[Step, ...]

    def named(self, name: str) -> int:
        """The number of the step with this name."""
        (at,) = [k for k, step in enumerate(self.steps, 1) if step.name == name]
        return at

    def waiting(self, name: str, *, more: Iterable[str]) -> Model:
        """This model with one step waiting for ``more`` steps as well."""
        at = self.named(name)
        after = self.steps[at - 1].after | {self.named(other) for other in more}
        steps = list(self.steps)
        steps[at - 1] = replace(steps[at - 1], after=after)
        return replace(self, steps=tuple(steps))

    @property
    def cells(self) -> frozenset[str]:
        out = set()
        for step in self.steps:
            out |= {cell for cell, _ in step.reads | step.writes}
            out |= {cell for pair in step.copies for cell in pair}
        return frozenset(out)

    def tla(self) -> str:
        """The module that fills in the constants of ``Steps.tla``."""

        def column(name: str, rows: Sequence[str]) -> str:
            lines = [
                f"  {row}{',' if k < len(rows) else ''} \\* {k}"
                for k, row in enumerate(rows, 1)
            ]
            return "\n".join([f"The{name} == <<", *lines, ">>"])

        def pairs(items: Pairs) -> str:
            shown = (f"<<{_text(a)}, {_text(b)}>>" for a, b in sorted(items))
            return "{" + ", ".join(shown) + "}"

        steps = self.steps
        after = ["{" + ", ".join(map(str, sorted(s.after))) + "}" for s in steps]
        names = [f"  {k}: {_text(s.name)}" for k, s in enumerate(steps, 1)]
        parts = [
            f"---- MODULE {self.name} ----",
            f"(* {_plain(self.about)}",
            *names,
            "*)",
            "EXTENDS Naturals, Sequences",
            column("After", after),
            column("Reads", [pairs(s.reads) for s in steps]),
            column("Writes", [pairs(s.writes) for s in steps]),
            column("Copies", [pairs(s.copies) for s in steps]),
            "TheCells == {" + ", ".join(map(_text, sorted(self.cells))) + "}",
            "VARIABLES done, mem",
            "INSTANCE Steps WITH After <- TheAfter, Reads <- TheReads,",
            "  Writes <- TheWrites, Copies <- TheCopies, Cells <- TheCells",
            "====",
        ]
        return "\n".join(parts) + "\n"

    def write(self, directory: Path) -> None:
        """The module, ``Steps.tla``, and one configuration for each question."""
        directory.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(HERE / "Steps.tla", directory / "Steps.tla")
        directory.joinpath(f"{self.name}.tla").write_text(self.tla())
        directory.joinpath(f"{self.name}.safety.cfg").write_text(SAFETY)
        directory.joinpath(f"{self.name}.progress.cfg").write_text(PROGRESS)


def _plain(text: str) -> str:
    """Text that ends neither a TLA+ comment nor a TLA+ string."""
    if not re.fullmatch(r"[\w .,:;=+\-\[\]#/']*", text, flags=re.ASCII):
        raise CannotModel(f"{text!r} cannot be written in a model")
    return text


def _text(text: str) -> str:
    return f'"{_plain(text)}"'


def _cell(array: str, index: Iterable[int]) -> str:
    return f"{array}[{', '.join(map(str, index))}]"


# }}}


# {{{ what a term touches


@dataclass
class _Instance:
    """One run of one statement: its loop values and its cells, in order."""

    stmt: Any
    at: tuple[int, ...]
    reads: list[tuple[str, tuple[int, ...]]] = field(default_factory=list)
    writes: list[tuple[str, tuple[int, ...]]] = field(default_factory=list)

    @property
    def name(self) -> str:
        return _cell(self.stmt.id, self.at)


def _arguments(term: Any, sizes: Mapping[str, int]) -> dict[str, Any]:
    out: dict[str, Any] = dict(sizes)
    for name, typ in term.params:
        if isinstance(typ, ArrType):
            shape = tuple(eval_dim_expr(axis, sizes) for axis in typ.axes)
            out[name] = Arr.from_numpy(np.zeros(shape, native_storage(typ.dtype)))
        elif name not in out:
            out[name] = 0
    return out


def _instances(term: Any, arguments: Mapping[str, Any]) -> list[_Instance]:
    """Every statement instance in the order :func:`interpret` runs them."""
    stmts = {stmt.id: stmt for stmt in term.stmts}
    for stmt in term.stmts:
        subscripts = [stmt.assignee.indices, stmt.guard]
        subscripts += [a.indices for a in accesses_in(stmt.expr)]
        if any(accesses_in(part) for part in subscripts if part is not None):
            raise CannotModel(f"{stmt.id}: a subscript or a condition reads data")
    log: list[Any] = []
    interpret(term, arguments, log=log)
    out: list[_Instance] = []
    for touch in log:
        fresh = not out or (out[-1].stmt.id, out[-1].at) != (touch.stmt, touch.coords)
        if fresh:
            out.append(_Instance(stmts[touch.stmt], touch.coords))
        kind = out[-1].writes if touch.kind == "write" else out[-1].reads
        kind.append((touch.array, tuple(int(k) for k in touch.cell)))
    return out


def _expected(
    instances: Iterable[_Instance],
) -> dict[str, list[tuple[str, tuple[int, ...], str]]]:
    """Who wrote what each instance reads, with every array in its own memory."""
    memory: dict[tuple[str, tuple[int, ...]], str] = {}
    out = {}
    for run in instances:
        out[run.name] = [
            (array, cell, memory.get((array, cell), "no write"))
            for array, cell in run.reads
        ]
        for key in run.writes:
            memory[key] = run.name
    return out


# }}}


# {{{ work-group barriers and local memory


class _Item:
    """The lowered kernel as one work item of the first group runs it."""

    def __init__(self, schedule: Any, entry: Any, order: Sequence[Any], sizes: Any):
        self.schedule, self.entry, self.order = schedule, entry, order
        self.sizes = sizes
        self.statement = {
            insn: stmt for stmt, insn in schedule.lowering.insn_ids.items()
        }

    def domain(self, inames: Iterable[str], known: Mapping[str, int]) -> isl.Set:
        out = as_isl_set(self.entry.get_inames_domain(frozenset(inames)))
        for name, value in {**self.sizes, **known}.items():
            for kind in (isl.dim_type.param, isl.dim_type.set):
                at = out.find_dim_by_name(kind, name)
                if at >= 0:
                    out = out.fix_val(kind, at, value)
        return out

    def walk(self, at: int, end: int, known: dict[str, int]) -> Iterable[Any]:
        """Barriers, and instructions with their loop values, as this item meets them.
        """
        while at < end:
            item = self.order[at]
            kind = type(item).__name__
            if kind == "EnterLoop":
                depth, close = 1, at
                while depth:
                    close += 1
                    depth += {"EnterLoop": 1, "LeaveLoop": -1}.get(
                        type(self.order[close]).__name__, 0
                    )
                for value in _values(self.domain([item.iname], known), item.iname):
                    yield from self.walk(at + 1, close, {**known, item.iname: value})
                at = close
            elif kind == "Barrier":
                if (item.synchronization_kind, item.mem_kind) != ("local", "local"):
                    raise CannotModel(f"{item} is not a local barrier")
                yield None
            elif kind == "RunInstruction":
                insn = self.entry.id_to_insn[item.insn_id]
                here = {n: v for n, v in known.items() if n in insn.within_inames}
                if not self.domain(insn.within_inames, here).is_empty():
                    yield insn, here
            elif kind not in ("CallKernel", "ReturnFromKernel"):
                raise CannotModel(f"{item} is not modelled")
            at += 1

    def source(self, insn: Any, here: Mapping[str, int]) -> str:
        """The statement instance of the term that this instruction runs."""
        stmt = self.statement.get(insn.id)
        if stmt is None:
            raise CannotModel(f"instruction {insn.id} has no statement of its own")
        plan = self.schedule
        layout = plan._layout
        point = [layout.index(stmt), *(here[n] for n in layout.coords[stmt])]
        moved = plan._reindex.intersect_domain(plan._origin)
        point += [0] * (moved.dim(isl.dim_type.out) - len(point))
        for k, value in enumerate(point):
            moved = moved.fix_val(isl.dim_type.out, k, value)
        origin = moved.domain()
        for name, value in self.sizes.items():
            k = origin.find_dim_by_name(isl.dim_type.param, name)
            if k >= 0:
                origin = origin.fix_val(isl.dim_type.param, k, value)
        found = _points(origin)
        if len(found) != 1:
            raise CannotModel(f"{insn.id} at {here} runs {len(found)} instances")
        depth = len(plan._origin_layout.coords[stmt])
        return _cell(stmt, found[0][1 : 1 + depth])


def _values(domain: isl.Set, iname: str) -> list[int]:
    at = domain.find_dim_by_name(isl.dim_type.set, iname)
    if at < 0:
        raise CannotModel(f"loop {iname} has no domain")
    count = domain.dim(isl.dim_type.set)
    alone = domain.project_out(isl.dim_type.set, at + 1, count - at - 1)
    return [p[0] for p in _points(alone.project_out(isl.dim_type.set, 0, at))]


def _points(domain: isl.Set) -> list[tuple[int, ...]]:
    count = domain.dim(isl.dim_type.set)
    out: list[tuple[int, ...]] = []
    domain = domain.project_out(
        isl.dim_type.param, 0, domain.dim(isl.dim_type.param)
    )

    def visit(point: Any) -> None:
        out.append(
            tuple(
                int(point.get_coordinate_val(isl.dim_type.set, k).to_python())
                for k in range(count)
            )
        )

    domain.foreach_point(visit)
    return sorted(out)


def _subscripts(expr: Any) -> list[tuple[str, tuple[Any, ...]]]:
    from loopy.symbolic import WalkMapper

    found: list[tuple[str, tuple[Any, ...]]] = []

    class Walk(WalkMapper):
        def map_subscript(self, node: Any) -> None:
            found.append((node.aggregate.name, node.index_tuple))

        def map_reduction(self, node: Any) -> None:
            raise CannotModel(f"the reduction {node} was not lowered")

    Walk()(expr)
    return found


def _integer(expr: Any, known: Mapping[str, int]) -> int:
    from loopty.ir.expr import eval_expr

    return int(eval_expr(expr, dict(known)))


def work_group(
    schedule: Any,
    sizes: Mapping[str, int],
    *,
    name: str = "WorkGroup",
    order: Sequence[Any] | None = None,
    storage: Mapping[str, str] | None = None,
) -> Model:
    """The first work group of a launch: its items, its barriers, its local memory.

    The order is the linearization that code is generated from and the cells are
    the addresses in it. ``order`` and ``storage`` stand in for them only to plant
    an error.
    """
    checked = getattr(schedule, "_checked_exchange", None)
    unit = checked.unit if checked is not None else _linearized(schedule._code)
    entry = unit.default_entrypoint
    order = tuple(entry.linearization if order is None else order)
    if sum(type(item).__name__ == "CallKernel" for item in order) != 1:
        raise CannotModel("more than one launch")

    from loopy import AddressSpace
    from loopy.kernel.data import GroupInameTag, LocalInameTag

    temporaries = entry.temporary_variables
    local = {
        n for n, tv in temporaries.items() if tv.address_space == AddressSpace.LOCAL
    }
    logical = {}
    for array, window in schedule.windows.items():
        for producer in window.producers:
            insn = entry.id_to_insn.get(schedule.lowering.insn_ids[producer.id])
            for written in insn.assignee_var_names() if insn else ():
                logical[written] = array

    def address(temp: str, index: Sequence[Any], known: Mapping[str, int]) -> str:
        tv = temporaries[temp]
        base = (storage or {}).get(temp) or tv.base_storage or temp
        flat = tv.offset + sum(
            _integer(part, known) * _integer(tag.stride, known)
            for part, tag in zip(index, tv.dim_tags, strict=True)
        )
        return _cell(base, [flat])

    lanes: dict[int, dict[str, None]] = defaultdict(dict)
    first = {}
    for iname in sorted(entry.all_inames()):
        for tag in entry.iname_tags_of_type(iname, LocalInameTag):
            lanes[tag.axis][iname] = None
        if entry.iname_tags_of_type(iname, GroupInameTag):
            first[iname] = 0
    axes = sorted(lanes)
    widths = [
        max(int(entry.get_constant_iname_length(n)) for n in lanes[axis])
        for axis in axes
    ]

    expected = _expected(_instances(schedule.term, _arguments(schedule.term, sizes)))
    items = list(itertools.product(*map(range, widths)))
    plan = _Item(schedule, entry, order, dict(sizes))
    walks = []
    for lane in items:
        known = dict(first)
        for axis, value in zip(axes, lane, strict=True):
            known.update(dict.fromkeys(lanes[axis], value))
        walks.append(list(plan.walk(0, len(order), known)))
    barriers = max(sum(step is None for step in walk) for walk in walks)

    steps = [Step(f"barrier {k + 1}") for k in range(barriers)]
    arrivals: list[dict[int, int | None]] = [{} for _ in range(barriers)]
    for number, walk in enumerate(walks):
        last: int | None = None
        met = 0
        for what in walk:
            if what is None:
                arrivals[met][number] = last
                met += 1
                last = met
                continue
            insn, here = what
            run = plan.source(insn, here)
            wanted: dict[str, list[str]] = defaultdict(list)
            for array, _, value in expected[run]:
                wanted[array].append(value)
            known = {**sizes, **here}
            reads = set()
            for temp, index in _subscripts(insn.expression):
                if temp not in local:
                    continue
                if not wanted[logical[temp]]:
                    raise CannotModel(f"{run} reads {temp} more often than its term")
                value = wanted[logical[temp]].pop(0)
                reads.add((address(temp, index, known), value))
            if any(left for a, left in wanted.items() if a in logical.values()):
                raise CannotModel(f"{run} reads its windows less often than its term")
            writes = set()
            target = insn.assignee
            if isinstance(target, SUBSCRIPT_TYPES) and target.aggregate.name in local:
                cell = address(target.aggregate.name, target.index_tuple, known)
                writes.add((cell, run))
            if not reads and not writes:
                continue
            steps.append(
                Step(
                    f"item {number}: {run}",
                    frozenset() if last is None else frozenset({last}),
                    frozenset(reads),
                    frozenset(writes),
                )
            )
            last = len(steps)
    for k, arrived in enumerate(arrivals):
        after = {at for at in arrived.values() if at is not None}
        if len(arrived) < len(items):
            after.add(k + 1)  # an item that never comes: the others wait for ever
        steps[k] = replace(steps[k], after=frozenset(after))
    shown = ", ".join(f"{key}={value}" for key, value in sorted(sizes.items()))
    about = f"The first of the work groups of {schedule.term.name}: "
    about += f"{len(items)} items, {barriers} barriers, {shown}"
    return Model(name, about, tuple(steps))


# }}}


# {{{ the arena of a pipeline


def arena(
    pipeline: Any,
    sizes: Mapping[str, int],
    *,
    name: str = "Arena",
    plan: Any = None,
) -> Model:
    """A pipeline whose internal buffers share one arena, as ``plan_arena`` lays it.

    Buffers that start as zeros are cleared first, as the emitted entry point does.
    When a buffer's interval ends, its bytes are wiped: a later read of the buffer,
    or of another one that is in use on the same bytes, then finds the wrong value.
    """
    sizes = {**pipeline.size_hints, **sizes}
    plan = pipeline.plan_arena(sizes=sizes) if plan is None else plan
    buffers = plan.allocations
    grain = 0
    for buffer in buffers.values():
        grain = math.gcd(grain, buffer.offset, np.dtype(buffer.dtype).itemsize)

    def cells(buffer: str, element: int) -> list[str]:
        at = buffers[buffer]
        size = np.dtype(at.dtype).itemsize
        start = at.offset + element * size
        return [_cell("arena", [b]) for b in range(start, start + size, grain)]

    def whole(buffer: str) -> list[str]:
        at = buffers[buffer]
        return [
            cell
            for element in range(at.nbytes // np.dtype(at.dtype).itemsize)
            for cell in cells(buffer, element)
        ]

    steps: list[Step] = []

    def add(label: str, reads: Iterable = (), writes: Iterable = ()) -> None:
        after = frozenset({len(steps)}) if steps else frozenset()
        steps.append(Step(label, after, frozenset(reads), frozenset(writes)))

    memory: dict[tuple[str, int], str] = {}
    for buffer, spec in pipeline.buffer_specs.items():
        if buffer in buffers and spec.zero_init:
            value = f"{buffer} is zero"
            add(f"clear {buffer}", writes=[(c, value) for c in whole(buffer)])
            elements = buffers[buffer].nbytes // np.dtype(spec.dtype).itemsize
            memory.update({(buffer, k): value for k in range(elements)})

    def stage(flat: Any, loops: dict[str, int]) -> None:
        here = {**sizes, **loops}
        own = {
            size: eval_dim_expr(text, here)
            for size, text in pipeline._stage_size_maps[flat.index].items()
        }
        label = flat.stage.name or flat.term.name
        if loops:
            label += " " + " ".join(f"{k}={v}" for k, v in loops.items())
        from loopty.pipeline.arena import _resolve_binding_c_offset

        places = {}
        arguments = _arguments(flat.term, own)
        for param, typ in flat.term.params:
            if not isinstance(typ, ArrType):
                bound = flat.resolved_args[param]
                if isinstance(bound, str) and bound in here:
                    arguments[param] = here[bound]
                continue
            buffer, offset, _ = _resolve_binding_c_offset(
                flat.resolved_args[param], pipeline._buffer_shapes, own
            )
            shape = tuple(eval_dim_expr(axis, own) for axis in typ.axes)
            start = 0 if offset is None else eval_dim_expr(offset, here)
            places[param] = buffer, start, shape
        for run in _instances(flat.term, arguments):
            title = f"{label}: {run.name}"

            def element(array: str, index: tuple[int, ...]) -> tuple[str, int] | None:
                if array not in places or places[array][0] not in buffers:
                    return None
                buffer, start, shape = places[array]
                return buffer, start + int(np.ravel_multi_index(index, shape))

            reads, writes = [], []
            for key in run.reads:
                if (at := element(*key)) is not None:
                    if at not in memory:
                        raise CannotModel(f"{title} reads {at}, which nobody wrote")
                    reads += [(cell, memory[at]) for cell in cells(*at)]
            for key in run.writes:
                if (at := element(*key)) is not None:
                    memory[at] = title
                    writes += [(cell, title) for cell in cells(*at)]
            if reads or writes:
                add(title, reads, writes)

    runs: list[tuple[Any, dict[str, int]]] = []

    def unroll(nodes: Sequence[Any], loops: dict[str, int], at: int) -> int:
        for node in nodes:
            if not hasattr(node, "stages"):
                runs.append((pipeline._flat_stages[at], loops))
                at += 1
                continue
            count = eval_dim_expr(node.count, {**sizes, **loops})
            after = at + _stages_in(node)
            for value in range(count):
                unroll(node.stages, {**loops, node.var: value}, at)
            at = after
        return at

    unroll(pipeline.stages, {}, 0)
    for number, (flat, loops) in enumerate(runs):
        stage(flat, loops)
        if number + 1 == len(runs):
            break
        coming = runs[number + 1][0].index
        for buffer, at in buffers.items():
            held = range(at.first_write, at.last_read + 1)
            if flat.index in held and coming not in held:
                wiped = [(cell, "given up") for cell in whole(buffer)]
                add(f"give up {buffer} #{number + 1}", writes=wiped)
    shown = ", ".join(f"{key}={value}" for key, value in sorted(sizes.items()))
    about = f"The arena of the pipeline {pipeline.name}: {len(buffers)} buffers in "
    about += f"{plan.arena_bytes} bytes, {len(runs)} stages run, {shown}"
    return Model(name, about, tuple(steps))


def _stages_in(node: Any) -> int:
    return sum(
        _stages_in(child) if hasattr(child, "stages") else 1 for child in node.stages
    )


# }}}


# {{{ chunks, halos and the slots of a stream


class _Recorded(OutOfCoreStream):
    """The streaming engine, with commands that are written down and not run."""

    def __init__(self, kernel: Any, ring_depth: int) -> None:
        context = SimpleNamespace()
        queues = {
            f"{name}_queue" if name else "queue": SimpleNamespace(
                context=context, device=None, flush=lambda: None
            )
            for name in ("", "h2d", "d2h")
        }
        super().__init__(self, backend="opencl", ring_depth=ring_depth, **queues)
        self.kernel = kernel
        self.steps: list[Step] = []
        self.last_host: int | None = None
        self.last_in: dict[int, int] = {}
        self.launched = 0
        self.chunks: tuple[ChunkSpec, ...] = ()
        self.wanted: dict[int, list[tuple[str, int]]] = {}

    def host(self, label: str, after: Iterable[int] = (), **touches: Any) -> int:
        """A step of the host, which does one thing after another."""
        before = set() if self.last_host is None else {self.last_host}
        self.steps.append(Step(label, frozenset({*before, *after}), **touches))
        self.last_host = len(self.steps)
        return self.last_host

    def command(
        self, queue: Any, label: str, wait_for: Iterable[int] | None, **touches: Any
    ) -> int:
        """A command on an in-order queue, after the host has put it there."""
        posted = self.host(f"post {label}")
        after = {posted, *(wait_for or ())}
        if id(queue) in self.last_in:
            after.add(self.last_in[id(queue)])
        self.steps.append(Step(label, frozenset(after), **touches))
        self.last_in[id(queue)] = len(self.steps)
        return len(self.steps)

    def slot(self, buffer: Any) -> str:
        for side, slots in (("in", self._in_slots), ("out", self._out_slots)):
            for array, places in slots.items():
                for k, place in enumerate(places):
                    if place is buffer:
                        return f"{array}.{side}{k}"
        raise CannotModel("a command uses a buffer that is no slot")

    # The hooks of the engine.

    def _ensure_opencl_slots(self, in_req: Any, out_req: Any, fixed: int) -> None:
        def fresh(_: int) -> Any:
            return SimpleNamespace()

        self._grow_slots(in_req, self._in_slots, self._in_nbytes, fresh)
        self._grow_slots(out_req, self._out_slots, self._out_nbytes, fresh)

    def _opencl_make_device_view(self, slot_buf: Any, shape: Any, dtype: Any) -> Any:
        return SimpleNamespace(slot=self.slot(slot_buf), shape=shape, dtype=dtype)

    def _opencl_enqueue_h2d(
        self, arg_name: str, slot_idx: int, host_arr: Any, wait_for: Any, prev: Any
    ) -> int:
        slot = self.slot(self._in_slots[arg_name][slot_idx])
        # The host array holds its own indices, so this copy says what it copies.
        writes = {
            (_cell(slot, [k]), _cell(arg_name, [int(at)]))
            for k, at in enumerate(host_arr)
        }
        label = f"copy {arg_name} of chunk {self.launched} in"
        return self.command(
            self._h2d_queue, label, wait_for, writes=frozenset(writes)
        )

    def launch(self, queue: Any, *, wait_for: Any = None, **given: Any) -> int:
        given.pop("auto_events", None)
        chunk = self.chunks[self.launched]
        self.launched += 1
        arguments = dict(given)
        views = {}
        for array, view in given.items():
            if hasattr(view, "slot"):
                views[array] = view.slot
                arguments[array] = Arr.from_numpy(np.zeros(view.shape))
        reads, writes = set(), set()
        for run in _instances(self.kernel.term, arguments):
            for array, (at,) in run.writes:
                whole = chunk.write_start + at
                wanted = self.wanted[whole]
                if [a for a, _ in run.reads] != [a for a, _ in wanted]:
                    raise CannotModel("a chunk reads other arrays than the whole does")
                for (source, (cell,)), (_, index) in zip(
                    run.reads, wanted, strict=True
                ):
                    reads.add((_cell(views[source], [cell]), _cell(source, [index])))
                writes.add((_cell(views[array], [at]), _cell(array, [whole])))
        return self.command(
            queue, f"compute chunk {chunk.chunk_id}", wait_for,
            reads=frozenset(reads), writes=frozenset(writes),
        )

    def _opencl_enqueue_d2h(
        self, arg_name: str, slot_idx: int, host_dst: Any, wait_for: Any
    ) -> int:
        slot = self.slot(self._out_slots[arg_name][slot_idx])
        reads, writes = set(), set()
        for k, at in enumerate(host_dst):
            value = _cell(arg_name, [int(at)])
            reads.add((_cell(slot, [k]), value))
            writes.add((f"host {value}", value))
        label = f"copy {arg_name} of chunk {self.launched - 1} out"
        return self.command(
            self._d2h_queue, label, wait_for,
            reads=frozenset(reads), writes=frozenset(writes),
        )

    def _opencl_wait_events(self, events: Any) -> None:
        if events:
            count = sum(step.name.startswith("host waits") for step in self.steps)
            self.host(f"host waits #{count + 1}", events)


def stream(
    kernel: Any,
    partition: ChunkPartition,
    *,
    ring_depth: int,
    name: str = "Stream",
    engine: type[_Recorded] = _Recorded,
) -> Model:
    """What the streaming engine puts on its three queues for these chunks.

    ``kernel`` takes ``x``, the part of the input that the chunk holds, fills the
    chunk's cells of ``y``, and is told ``left_halo``. The engine itself runs, with
    queues that write down each command, its waits and the slots it uses. The whole
    array as one chunk says which input each output needs.
    """
    total = partition.total_size
    one = {
        "x": Arr.from_numpy(np.zeros(total)),
        "y": Arr.from_numpy(np.zeros(total)),
        "left_halo": 0,
    }
    recorded = engine(kernel, ring_depth)
    recorded.chunks = partition.chunks
    for run in _instances(kernel.term, one):
        for _, (at,) in run.writes:
            if at in recorded.wanted:
                raise CannotModel("the kernel writes an output twice")
            recorded.wanted[at] = [(array, cell) for array, (cell,) in run.reads]
    outputs = np.arange(total, dtype=np.float64)
    recorded.run(
        partition,
        inputs={"x": np.arange(total, dtype=np.float64)},
        outputs={"y": outputs},
        step_kwargs=lambda chunk: {"left_halo": chunk.left_halo},
    )
    if not np.array_equal(outputs, np.arange(total)):
        raise CannotModel("the engine wrote the output without a command")
    found = {(f"host y[{k}]", f"y[{k}]") for k in range(total)}
    recorded.host("the caller reads y", reads=frozenset(found))
    about = f"The stream of {kernel.term.name}: {len(partition.chunks)} chunks of "
    about += f"{total} cells, ring depth {ring_depth}"
    return Model(name, about, tuple(recorded.steps))


# }}}


# {{{ the ring buffer


def ring(
    before: Any,
    after: Any,
    sizes: Mapping[str, int],
    *,
    name: str = "Ring",
) -> Model:
    """The term that ``ring_buffer`` made, beside the term it was given.

    ``before`` and ``after`` are terms. Every statement they share has to read what
    it read before. The shifts of a register ring are new: they move what they find.
    """
    old = _instances(before, _arguments(before, sizes))
    expected = _expected(old)
    buffers = {n for n, _ in before.temporaries} - {n for n, _ in after.temporaries}
    fresh = {n for n, _ in after.temporaries} - {n for n, _ in before.temporaries}
    if len(buffers) != 1 or not fresh:
        raise CannotModel("the two terms do not differ by one ring")
    known = {stmt.id for stmt in before.stmts}
    steps: list[Step] = []
    ran = []
    for run in _instances(after, _arguments(after, sizes)):
        reads = [_cell(array, cell) for array, cell in run.reads if array in fresh]
        writes = [_cell(array, cell) for array, cell in run.writes if array in fresh]
        pairs: dict[str, Any] = {}
        if run.stmt.id in known:
            ran.append(run.name)
            found = expected.get(run.name, ())
            wanted = [value for array, _, value in found if array in buffers]
            if len(wanted) != len(reads):
                raise CannotModel(f"{run.name} reads the ring {len(reads)} times")
            pairs["reads"] = frozenset(zip(reads, wanted, strict=True))
            pairs["writes"] = frozenset((cell, run.name) for cell in writes)
        elif not reads:
            pairs["writes"] = frozenset((cell, "zero") for cell in writes)
        elif len(reads) == 1 and isinstance(run.stmt.expr, SUBSCRIPT_TYPES):
            pairs["copies"] = frozenset((cell, reads[0]) for cell in writes)
        else:
            raise CannotModel(f"{run.name} is neither a shift nor a start")
        if any(pairs.values()):
            last = frozenset({len(steps)}) if steps else frozenset()
            steps.append(Step(run.name, last, **pairs))
    if sorted(ran) != sorted(run.name for run in old):
        raise CannotModel("the ring changed which instances run")
    shown = ", ".join(f"{key}={value}" for key, value in sorted(sizes.items()))
    slots = ", ".join(sorted(fresh))
    about = f"{after.name}: {slots} in place of {buffers.pop()}, {shown}"
    return Model(name, about, tuple(steps))


# }}}


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    sys.path += [str(HERE), str(HERE.parent / "tests" / "kernels")]
    import model_plans

    for make in model_plans.MODELS.values():
        model = make()
        model.write(Path(sys.argv[1]))
        print(f"{model.name}: {len(model.steps)} steps. {model.about}")
