"""Core Tracer state, loop tracking, branch paths, and statement recording."""

from __future__ import annotations

import sys
import threading
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from lanky.terms import Subscript, Sum, Var

from loopty.ir.bytecode import (
    loops_back,
    normalize_offset,
    overwritten_before_read,
)
from loopty.ir.description import fast_init_args as init_args
from loopty.ir.expr import (
    COMPARISON_TYPES,
    EXPR_NODE_TYPES,
    LOGICAL_NOT_TYPES,
    SUBSCRIPT_TYPES,
    VAR_TYPES,
)
from loopty.ir.flow import domain_set, is_isl_keyword
from loopty.ir.idx import Reflections
from loopty.ir.term import Access, ArrType, Binder, Reduction, ScopedTemp, Stmt
from loopty.ir.trace.guards import (
    _conjuncts,
    _domain_texts,
    _unstated,
    constraints_of,
)
from loopty.ir.trace.hooks import _if_clause_question
from loopty.ir.trace.join import (
    _arrays_read,
    _CallRecord,
    _choice_hint,
    _EmptyPath,
    _Evaluated,
    _HeldRead,
    _JoinMixin,
    _Loop,
    _ReadUse,
    _Record,
    _Run,
    _same,
)
from loopty.ir.trace.locals import _LocalsMixin
from loopty.ir.trace.messages import (
    _TRACERS,
    _UNBOUND,
    TraceError,
    _abandoned_message,
    _body_location,
    _Carried,
    _carried_message,
    _domain_text,
    _escaped_message,
    _location,
    _probe_message,
    _shown,
)
from loopty.ir.trace.proxies import (
    SymArr,
    SymDom,
    _exact_guard,
    _key_of,
    _key_text,
    _refuse_arithmetic,
    _refuse_bitwise,
    _subscript,
)
from loopty.ir.trace.reductions import _nodes, accesses_in
from loopty.ir.trace.specs import _variable_names
from loopty.ir.trace.state import (
    _binding_probes,
    _changed,
    _loop_variables,
    _Own,
    _same_value,
    _snapshot,
)
from loopty.ir.trace.unrolling import Unrolled

#: How many runs a trace may take, one per path through the body's branches.
#: ``k`` conditions in sequence make ``2^k`` paths, and each path is one more
#: run of the body; past this the body is refused, with what to write instead.
MAX_RUNS = 256

#: How many truth values one run may ask for. A loop that does not end, a
#: ``while True`` around a branch on a traced condition, asks without end.
MAX_ASKS = 10_000

_COMPLEMENT = {"<": ">=", "<=": ">", ">": "<=", ">=": "<", "==": "!=", "!=": "=="}


def _current_max_asks() -> int:
    """Active ``MAX_ASKS``, honoring monkeypatches on :mod:`loopty.ir.trace`."""
    return getattr(sys.modules.get("loopty.ir.trace"), "MAX_ASKS", MAX_ASKS)


def _current_max_runs() -> int:
    """Active ``MAX_RUNS``, honoring monkeypatches on :mod:`loopty.ir.trace`."""
    return getattr(sys.modules.get("loopty.ir.trace"), "MAX_RUNS", MAX_RUNS)


def _normalize_offset(code: Any, offset: int) -> int:
    """Active ``normalize_offset``, honoring monkeypatches on :mod:`loopty.ir.trace`."""
    fn = getattr(
        sys.modules.get("loopty.ir.trace"), "normalize_offset", normalize_offset
    )
    return fn(code, offset)


class Tracer(_LocalsMixin, _JoinMixin):
    """The state of one trace: open loops, the path taken, recorded statements."""

    def __init__(self, name: str, params: Mapping[str, Any]) -> None:
        self.name = name
        self.params = dict(params)
        #: The array parameters with their resolved types, filled in by
        #: :func:`trace` as the proxies are built. A reduction needs them to
        #: read off the exactness class of what it accumulates.
        self.array_types: dict[str, ArrType] = {}
        self.temporaries: dict[str, ArrType] = {}
        self._uninitialized_temps: set[str] = set()
        self.scoped_temporaries: dict[str, ScopedTemp] = {}
        self._closed_scoped: dict[str, _Loop] = {}
        self.inherits: dict[str, str] = {}
        self.called_with_distinct: set[str] = set()
        #: The isl parameters this trace reflects its non-affine bounds into,
        #: allocated once for the whole term so that ``cnt[r]`` is one parameter
        #: in every domain and cannot collide with a size the kernel declares.
        self.reflections = Reflections(params)
        self.loops: list[_Loop] = []
        self.stmts: list[Stmt] = []
        self._inames: set[str] = set()
        #: The loop levels that have closed, by iname, so that a statement
        #: mentioning one of their variables can be told which loop it is.
        self._closed: dict[str, _Loop] = {}
        #: Position of each open block in its parent, outermost first.
        self._path: list[int] = []
        #: How many children each open block has produced so far.
        self._counters: list[int] = [0]
        #: The calls with an effect outside the arrays that the body made, as
        #: ``(call, file:line)``, recorded by :class:`_CallWatch` and refused
        #: once the body has run.
        self.effects: list[tuple[str, str]] = []
        #: The thread running the body; calls on any other are not its effects.
        self.thread = threading.get_ident()
        #: The kernel whose body runs. :func:`trace` sets it.
        self.kernel: Any = None
        #: The names a guard may hand isl as integers: the sizes, the scalar
        #: parameters of an integral sort (filled in by :func:`trace` from the
        #: signature), and every loop variable, added as it is made. isl holds
        #: every name of a constraint as an integer, so a comparison naming
        #: anything else is not stated as one; see :func:`constraints_of`.
        self.integers: set[str] = set()
        #: The parameters the body read a ragged row's length as, by
        #: ``val.dom[r].size`` (:meth:`row_length`).
        self.lengths: set[str] = set()
        #: The kernel's own code, which is watched and followed wherever it is
        #: installed; see :class:`_Own`. :func:`trace` sets it.
        self.own: _Own | None = None
        #: The constant tables the body reads, by the name it reads each by,
        #: and the proxy each read goes through; see :meth:`table`.
        self.tables: dict[str, Any] = {}
        self._table_proxies: dict[str, SymArr] = {}
        #: The kernels the body calls, each inlined where it is called
        #: (:mod:`loopty.ir.calls`), as :class:`loopty.ir.term.Call` records.
        self.calls: list[Any] = []
        #: What the body requires of its sizes (:mod:`loopty.ir.size_conditions`).
        self.size_conditions: list[Any] = []
        #: The calls being inlined now, outermost first: their labels, and the
        #: kernel with the code of each function it was passed, so that a
        #: kernel that calls itself is refused (:mod:`loopty.ir.calls`).
        self.inlining: list[tuple[str, Any]] = []
        #: How many calls of each kernel the body has made, for their labels.
        self._call_counts: dict[str, int] = {}
        #: Every name a sum's binder has been given in this trace, and the
        #: binders of the generators being driven now, innermost last, each
        #: with the iterator that bound it and lanky's trace of its generator
        #: (see :meth:`bind`).
        self.binders: set[str] = set()
        self.open_binders: list[tuple[Any, Var, Any, Any]] = []
        #: The sums over a ``Fin`` of a number the body added up term by
        #: term, by the identity of the value each made; see
        #: :meth:`unrolled_sum`.
        self.unrolled: dict[int, tuple[Any, tuple[str, int]]] = {}
        #: Scalar expressions explicitly bound via :func:`loopty.let`, keyed by
        #: identity (holding a reference so object ids are not reused during
        #: tracing). Lowering hoists them once into ``PRIVATE`` temporaries.
        self.lets: dict[int, Any] = {}
        #: Every loop of the source as it was entered, a ``for`` or a sum's
        #: binder, with its line and the calls it is inside
        #: (:class:`loopty.ir.term.Binder`), which the term keeps for the
        #: handles a schedule names its loops by (:mod:`loopty.ir.handles`).
        self.binder_records: list[Binder] = []
        #: The loops over a fixed count this run walked point by point, and
        #: those of the run where they added most (:mod:`loopty.ir.trace.unrolling`).
        self.unrolled_loops: list[Unrolled] = []
        self.most_unrolled: list[Unrolled] = []
        # {{{ the runs and their paths
        #: The frame that calls the body, where a place in the source is
        #: counted from (:meth:`site`); :func:`trace` sets it.
        self.root: Any = None
        #: The runs so far, and the answers this run gives the conditions it
        #: asks first, the rest being ``True`` (:meth:`decide`).
        self.runs = 0
        self._forced: list[bool] = []
        #: This run's answers, in the order they were given, each a
        #: condition's index (:meth:`condition_index`) and its truth value.
        self.answers: list[tuple[int, bool]] = []
        #: The answers the statements recorded now are under, each with the
        #: loops open when it was given: one given inside a loop that has
        #: closed is no condition of what follows the loop (:meth:`path`).
        self._literals: list[tuple[int, bool, tuple[int, ...], str, Any]] = []
        #: How many truth values this run was asked for; see MAX_ASKS. And
        #: where, by the frame's code, its instruction and the open loops.
        self._asks = 0
        self._asked_at: set[Any] = set()
        #: The values this run asked the truth of, by identity, each with its
        #: condition's index: a value asked again is the same condition.
        self._asked_values: dict[int, tuple[Any, int]] = {}
        #: Every condition asked in any run, by index, as the trace computed
        #: it, with the line that asked it first.
        self.conditions: list[tuple[Any, str]] = []
        #: The conditions asked inside a sum's term, by index, each with the
        #: binders open where it was asked first, outermost first, and the
        #: line of the innermost sum's ``for`` clause: a branch there chooses
        #: between two terms of that sum, and the runs are joined into one
        #: sum whose term is a select (:meth:`joined`).
        self.in_sums: dict[int, tuple[tuple[str, ...], str]] = {}
        #: The line of the ``for`` clause each sum's binder was bound at.
        self._binder_lines: dict[str, str] = {}
        #: The write each condition is asked after, by index: the place of the
        #: last statement before the ask that writes an array the condition
        #: reads, or ``None``. ``if x[i] > 0:`` asked again after ``x[i] =
        #: -x[i]`` is another condition (:meth:`condition_index`).
        self._epochs: list[Any] = []
        #: The guard the term is being built under: ``None`` while a run
        #: records, since its statements are joined across runs first, and
        #: the joined path condition while each is built (:meth:`joined`).
        self.building: Any = None
        #: Whether the term is being built (:meth:`joined`), where a statement
        #: has its path, rather than recorded by a run, where it has none yet:
        #: a ``reduce_max`` asks isl for an empty domain only then.
        self.finishing = False
        #: The names given to places in the source, by the place, so that
        #: every run names a loop, a sum's binder and a call alike.
        self._named: dict[Any, str] = {}
        #: How many times this run has reached each place, by the loop it is
        #: in and the frames from the body down (:meth:`site`).
        self._reached: dict[Any, int] = {}
        #: Each loop of the source by its key: the loop it is inside.
        self._loop_parents: dict[Any, Any] = {}
        #: What this run recorded, and what every finished run did.
        self._run: _Run = _Run()
        self._done: list[_Run] = []
        # }}}

    # {{{ loops

    def fresh_iname(self, hint: str | None) -> str:
        """A loop variable name, from the ``for`` target when one can be read."""
        stem = hint if hint and hint.isascii() else f"i{len(self._inames)}"
        name = stem
        suffix = 0
        while (
            name in self._inames
            or self.reflections.taken(name)
            or is_isl_keyword(name)
        ):
            name = f"{stem}_{suffix}"
            suffix += 1
        self._inames.add(name)
        self.integers.add(name)
        # An iname and a reflected parameter share one isl space, so neither may
        # take a name the other has.
        self.reflections.reserve((name,))
        return name

    def enter_loop(
        self,
        bound: Any,
        hint: str | None,
        owner: Any = None,
        frame: Any = None,
        constraints: Callable[[Var], Sequence[Any]] | None = None,
        together: tuple[str, ...] = (),
    ) -> Var:
        """Open a loop level over ``0 <= i < bound`` and return its variable."""
        place = self.site("loop")
        parent = self.loops[-1].key if self.loops else None
        name = self._named.get(place)
        if name is None:
            name = self.fresh_iname(hint)
            self._named[place] = name
        var = Var(name)
        loop = _Loop(
            name,
            var,
            bound,
            owner,
            target=hint,
            key=place,
            parent=parent,
            together=together,
        )
        self._loop_parents[place] = parent
        self._run.children.setdefault(parent, []).append(("loop", place))
        self.binder_records.append(
            Binder(
                name,
                hint or name,
                _location(frame) if frame is not None else "",
                scope=tuple(label for label, _key in self.inlining),
            )
        )
        if constraints is not None:
            loop.constraints = tuple(constraints(var))
            dom = getattr(owner, "dom", None)
            spelled = _domain_text(dom) if isinstance(dom, SymDom) else "the domain"
            loop.texts = _domain_texts(loop.constraints, self, (), spelled)
        if frame is not None:
            loop.where = _location(frame)
            probes = _binding_probes(frame)
            if probes:
                raise TraceError(_probe_message(loop, probes))
            loop.state = _snapshot(frame, self._owned())
        self.loops.append(loop)
        self._path.append(self._position())
        self._counters.append(0)
        return var

    def _owned(self) -> set[int]:
        """The containers the tracer keeps for itself, by identity."""
        run = vars(self._run).values()
        return {id(value) for value in (*vars(self).values(), *run, _TRACERS.items)}

    def leave_loop(self, owner: Any = None, frame: Any = None) -> None:
        """Close the innermost loop level, refusing to close somebody else's."""
        if owner is not None and self.loops and self.loops[-1].owner is not owner:
            raise TraceError(_abandoned_message([self.loops[-1].iname]))
        loop = self.loops.pop()
        self._closed[loop.iname] = loop
        for scoped in self.scoped_temporaries.values():
            if loop.iname in scoped.scope and scoped.name not in self._closed_scoped:
                self._closed_scoped[scoped.name] = loop
        self._path.pop()
        self._counters.pop()
        if loop.state is None or frame is None:
            return
        carried = self._carried(loop, frame.f_locals, frame=frame)
        if carried:
            raise TraceError(_carried_message(loop, carried))

    def _carried(
        self, loop: _Loop, after: Mapping[str, Any], frame: Any = None
    ) -> list[_Carried]:
        """The state ``loop`` carries into its next iteration, with both values."""
        state = loop.state
        if state is None:
            return []
        closed = self._inames.difference(self.inames)
        out: list[_Carried] = []
        # A global is a name like a local, down to the loop's own target:
        # ``global i`` before ``for i in x.dom`` stores the target there. The
        # ``for`` stores it in one scope only, so a global that a helper
        # defined in the body rebinds under the name of a local target is
        # still state.
        stored = "name" if loop.target in state.local else "global"
        scopes = (
            (state.names, after, "name"),
            (state.globals, state.namespace, "global"),
        )
        for values, now, kind in scopes:
            for name, before in values.items():
                if name == loop.target and kind == stored:
                    continue
                if name in loop.together and kind == stored:
                    # Another name of the same for, bound before each pass.
                    continue
                value = now[name] if name in now else _UNBOUND
                if loop.target is None and value is loop.var:
                    # The target could not be read off the bytecode; the name
                    # still holding the loop's own variable is that target.
                    continue
                if _same_value(before, value):
                    continue
                if _loop_variables(before, closed):
                    continue
                if (
                    kind == "name"
                    and value is not _UNBOUND
                    and frame is not None
                    and overwritten_before_read(
                        frame.f_code,
                        _normalize_offset(frame.f_code, frame.f_lasti),
                        name,
                    )
                ):
                    continue
                holder = repr(name) if kind == "name" else f"the global {name!r}"
                out.append(_Carried(holder, name, name, before, value, kind))
        # A container whose name was rebound is reported as that rebinding.
        reported = {entry.name for entry in out}
        for held in state.held:
            change = None if held.root in reported else _changed(held, closed)
            if change is None:
                continue
            cell, before, value = change
            scope = "global " if held.scope == "global" else ""
            kind = type(held.container).__name__
            out.append(
                _Carried(
                    f"the {scope}{kind} {held.label!r}",
                    held.root,
                    cell,
                    before,
                    value,
                    "container",
                )
            )
        return out

    def _position(self) -> int:
        """The position of the next child of the innermost open block."""
        position = self._counters[-1]
        self._counters[-1] = position + 1
        return position

    @property
    def inames(self) -> tuple[str, ...]:
        """The enclosing inames, outermost first."""
        return tuple(loop.iname for loop in self.loops)

    @property
    def bounds(self) -> tuple[Any, ...]:
        """The exclusive bounds of the enclosing loops, outermost first."""
        return tuple(loop.bound for loop in self.loops)

    def loop_constraints(self) -> tuple[str, ...]:
        """The isl text of what else bounds the enclosing loops."""
        return (
            *(condition.constraint() for condition in self.size_conditions),
            *(text for loop in self.loops for text in loop.texts),
        )

    # }}}

    # {{{ branches: the path one run takes

    def begin_run(self, forced: Sequence[bool]) -> None:
        """Start a run of the body that answers its first conditions ``forced``."""
        self.runs += 1
        self._forced = list(forced)
        self.answers = []
        self._literals = []
        self._asks = 0
        self._asked_at = set()
        self._asked_values = {}
        self._reads: dict[int, _HeldRead] = {}
        self._closed_scoped = {}
        self.loops = []
        self.open_binders = []
        self.inlining = []
        self._path = []
        self._counters = [0]
        self.stmts = []
        self.calls = []
        self.size_conditions = []
        self.binder_records = []
        self.unrolled_loops = []
        self._reached = {}
        self._run = _Run()

    def row_length(self, bound: Any) -> Any:
        """``val.dom[r].size`` of a ragged row: the parameter its loop runs to."""
        if not (
            isinstance(bound, SUBSCRIPT_TYPES)
            and isinstance(bound.aggregate, VAR_TYPES)
        ):
            return bound
        families = {
            axis.name
            for typ in self.array_types.values()
            if typ.domain is None
            for axis, ragged in zip(typ.axes, typ.ragged, strict=True)
            if ragged and isinstance(axis, VAR_TYPES)
        }
        if bound.aggregate.name not in families:
            return bound
        name = self.reflections.symbol(bound)
        self.lengths.add(name)
        row = bound.index[0] if isinstance(bound.index, tuple) else bound.index
        if isinstance(row, VAR_TYPES) and row.name in self.inames:
            self.integers.add(name)
        return Var(name)

    def refuse_length_index(
        self, array: str, indices: Sequence[Any], where: str
    ) -> None:
        """Refuse a cell of ``array`` chosen by a ragged row's length."""
        if not self.lengths:
            return
        named = sorted(_variable_names(tuple(indices)) & self.lengths)
        if not named:
            return
        spelled = " and ".join(_shown(self.reflections.get(name)) for name in named)
        raise TraceError(
            f"{array}[{_key_text(_key_of(indices))}] at {where} picks its cell by "
            f"the length of a ragged row ({spelled}), which loopty reads as a "
            "value and as a bound, and not yet as an index. Loop over the row "
            "and test the position instead: 'for j in val.dom[r]:' and "
            "'if j + 1 == val.dom[r].size:'"
        )

    def refuse_length_row(
        self, spelled: Callable[[], str], index: Any, where: str
    ) -> None:
        """Refuse a row picked by a ragged row's length, at any depth of its index."""
        if not self.lengths:
            return
        named = sorted(_variable_names(index) & self.lengths)
        if not named:
            return
        lengths = " and ".join(_shown(self.reflections.get(name)) for name in named)
        raise TraceError(
            f"{spelled()} at {where} picks its row by the length of a ragged row "
            f"({lengths}), which loopty reads as a value and as a bound, and not "
            "yet as the index of a row. Write the lengths to an array in a "
            "kernel of its own, before this one, and pick the row by that "
            "array: 'size[r] = a.dom[r].size' there, 'b.dom[size[r]]' here"
        )

    def read_cell(self, cell: Subscript, where: str) -> Subscript:
        """Keep the identity of this evaluation, distinct from a fresh reread."""
        self._reads[id(cell)] = _HeldRead(cell, where, len(self.stmts), self.inames)
        return cell

    def _note_held_reads(self, value: Any, where: str) -> None:
        """Keep delayed uses for the write check after impossible paths are gone."""
        for node in _nodes(value):
            read = self._reads.get(id(node))
            if read is None:
                continue
            if read.position == len(self.stmts) and read.inames == self.inames:
                continue
            self._run.held_uses.append(
                _ReadUse(read, where, len(self.stmts), self.inames, self.domain())
            )

    def end_run(self, finished: bool) -> None:
        """Keep what the run recorded, unless it stopped at a path isl shows empty."""
        if finished:
            self.most_unrolled = max(
                self.most_unrolled,
                self.unrolled_loops,
                key=lambda loops: sum(loop.copies for loop in loops),
            )
            self._run.binders = list(self.binder_records)
            self._run.answers = dict(self.answers)
            self._done.append(self._run)

    def site(self, kind: str) -> Any:
        """Which place in the source the body is at, the same in every run."""
        frames: list[tuple[Any, int]] = []
        frame = sys._getframe(1)
        while frame is not None and frame is not self.root:
            frames.append(
                (frame.f_code, _normalize_offset(frame.f_code, frame.f_lasti))
            )
            frame = frame.f_back
        parent = self.loops[-1].key if self.loops else None
        place = (kind, parent, tuple(frames))
        count = self._reached.get(place, 0)
        self._reached[place] = count + 1
        return (*place, count)

    def condition_index(self, condition: Any, where: str, epoch: Any = None) -> int:
        """The index of ``condition`` among every condition any run asked."""
        for index, (known, _where) in enumerate(self.conditions):
            if self._epochs[index] == epoch and _same(known, condition):
                return index
        self.conditions.append((condition, where))
        self._epochs.append(epoch)
        return len(self.conditions) - 1

    def _epoch(self, condition: Any) -> Any:
        """Where this run last wrote an array ``condition`` reads, or ``None``."""
        reads = _arrays_read(condition)
        if not reads:
            return None
        for record in reversed(self._run.records):
            if record.stmt.assignee.array in reads:
                return record.key
        return None

    def decide(self, condition: Any, frame: Any) -> bool:
        """Answer the truth value a branch of the body asks ``condition`` for."""
        where = _location(frame)
        if any(isinstance(node, Sum | Reduction) for node in _nodes(condition)):
            raise TraceError(
                f"the condition {_shown(condition)!r} at {where} contains a reduction. "
                "A reduction in a branch predicate has no separate compiled "
                "instruction to compute its sum. Store the sum in an array in "
                "a preceding statement and test that cell in the condition"
            )
        sorts = {**self.params, **self.array_types}
        held = condition
        self._note_held_reads(held, where)
        condition = _exact_guard(condition, self)
        if isinstance(condition, bool):
            return condition
        # Python's own if: nothing refuses the integer ~ makes of a Python
        # bool natively, so the trace refuses it wherever it is.
        _refuse_bitwise(condition, sorts, where)
        _refuse_arithmetic(condition, sorts, where)
        escaped = _loop_variables(
            condition, self._inames, bound=self.inames, reflections=self.reflections
        )
        if escaped:
            loops = [self._closed[name] for name in sorted(escaped)]
            raise TraceError(
                _escaped_message(loops, f"the condition {_shown(condition)!r}", where)
            )
        binders = self.open_sum_binders()
        # A sum's generator is a loop of Python's that lanky runs once per
        # sum, at its generic point: asked again in one run, it is another
        # sum's (a helper's called twice), not another pass of a while.
        summing = self._driven_sum() if binders else None
        lasti = _normalize_offset(frame.f_code, frame.f_lasti)
        asking = (
            frame.f_code,
            lasti,
            tuple(id(loop) for loop in self.loops),
            summing,
        )
        if asking in self._asked_at and loops_back(frame.f_code, lasti):
            # The second pass of a while on it: the first may be an if
            # ending a while True, which asks once per pass as well.
            raise TraceError(_while_message(condition, where))
        self._asked_at.add(asking)
        self._asks += 1
        if self._asks > _current_max_asks():
            refusal = TraceError(_unending_message(condition, where))
            # The message already gives the count and the last condition.
            refusal.branch = ""
            raise refusal
        known = self._asked_values.get(id(held))
        if known is not None and known[0] is held:
            # The value Python holds, flag = x[i] > 0.0, asked again: what it
            # was when it was computed, whatever the run wrote since.
            index = known[1]
        else:
            index = self.condition_index(condition, where, self._epoch(condition))
            self._asked_values[id(held)] = (held, index)
        if binders:
            line = self._binder_lines.get(binders[-1]) or where
            self.in_sums.setdefault(index, (binders, line))
        for asked, value in self.answers:
            if asked == index:
                self._literal(index, value, where)
                return value
        position = len(self.answers)
        value = self._forced[position] if position < len(self._forced) else True
        self.answers.append((index, value))
        self._literal(index, value, where)
        return value

    def open_sum_binders(self) -> tuple[str, ...]:
        """The binders of the sums whose terms are being traced now, outermost first."""
        from lanky.terms import current_trace

        names = [var.name for _iterator, var, _domain, _trace in self.open_binders]
        trace = current_trace()
        if trace is not None:
            names.extend(var.name for var, _domain in trace.binders)
        return tuple(dict.fromkeys(names))

    def _driven_sum(self) -> int:
        """Which generator of this run lanky is driving now, by its trace."""
        from lanky.terms import current_trace

        trace = current_trace()
        for number, known in enumerate(self._run.sums):
            if known is trace:
                return number
        self._run.sums.append(trace)
        return len(self._run.sums) - 1

    def _literal(self, index: int, value: bool, where: str) -> None:
        """Put the answer on the path of what follows, unless it is on it already."""
        if any(known == index for known, _value, _term in self.path()):
            return
        term = self._said(index, value)
        if self._empty_with(term):
            raise _EmptyPath
        if self._empty_with(self._said(index, not value)):
            return
        if index not in self.in_sums and _arrays_read(self.conditions[index][0]):
            # Where it went on the path among the statements, for what a
            # write after it does to those under it (_refuse_stale_conditions).
            # A condition in a sum's term reads at the sum's points, which
            # its reduction lists, and is no evaluation of the statement's.
            parent = self.loops[-1].key if self.loops else None
            self._run.children.setdefault(parent, []).append(("cond", index))
            before = self.path()
            place = self.site("evaluation")
            key = (place, index, tuple(answer[:2] for answer in before))
            self._run.evaluations[key] = _Evaluated(
                index, before, tuple(self.loops), where
            )
            self._run.children[parent].append(("evaluation", key))
        self._literals.append(
            (index, value, tuple(id(loop) for loop in self.loops), where, term)
        )

    def _said(self, index: int, value: bool) -> Any:
        """Condition ``index``, or its negation, as a guard says it here."""
        from lanky.terms import Comparison

        condition = self.conditions[index][0]
        if value:
            return condition
        if (
            isinstance(condition, COMPARISON_TYPES)
            and condition.operator == "=="
            and _integral(condition, self)
        ):
            for below, above in (("<", ">"), (">", "<")):
                if self._empty_with(Comparison(condition.left, below, condition.right)):
                    return Comparison(condition.left, above, condition.right)
        return _negation(condition, self)

    def path(self) -> tuple[tuple[int, bool, Any], ...]:
        """The answers what the body records now is under, in the order given."""
        open_loops = tuple(id(loop) for loop in self.loops)
        return tuple(
            (index, value, term)
            for index, value, loops, _where, term in self._literals
            if open_loops[: len(loops)] == loops
        )

    def literal(self, index: int, value: bool) -> Any:
        """Condition ``index`` as a guard says it, or its negation."""
        condition = self.conditions[index][0]
        return condition if value else _negation(condition, self)

    def guard_of(self, path: Sequence[tuple[Any, Any, Any]]) -> Any:
        """The conjunction of the answers ``path``, or ``None``."""
        terms = [term for _index, _value, term in path]
        if not terms:
            return None
        if len(terms) == 1:
            return terms[0]
        from lanky.ir import LogicalAnd

        return LogicalAnd(tuple(terms))

    def path_guard(self) -> Any:
        """The path condition of what the body records now, or ``None``."""
        return self.guard_of(self.path())

    def attach_loop_guard(self, term: Any, where: str) -> None:
        """Attach a dynamic guard to the innermost open loop without branching."""
        if not self.loops:
            return
        index = self.condition_index(term, where, self._epoch(term))
        self._literals.append(
            (index, True, tuple(id(loop) for loop in self.loops), where, term)
        )

    def path_text(self, path: Sequence[tuple[Any, Any, Any]] | None = None) -> str:
        """A path condition as the source says it: ``a >= 2 and x[i] > 0``."""
        if path is None:
            path = self.path()
        return " and ".join(_shown(term) for _index, _value, term in path)

    def _empty_with(self, term: Any) -> bool:
        """Whether isl shows that no point of the loops takes the path and ``term``."""
        if not constraints_of(term, self):
            return False
        guard = self.guard_of((*self.path(), (None, None, term)))
        try:
            points = domain_set(
                self.inames,
                self.bounds,
                constraints=(*self.loop_constraints(), *constraints_of(guard, self)),
                reflections=self.reflections,
            )
            return bool(points.is_empty())
        except Exception:  # noqa: BLE001 - a set isl cannot read is no answer
            return False

    def guard(self) -> Any:
        """The guard the statement being built is under, or ``None``."""
        return self.building

    # }}}

    def domain(self) -> Any:
        """The isl set of the enclosing loop nest, narrowed by the guard."""
        return domain_set(
            self.inames,
            self.bounds,
            constraints=(
                *self.loop_constraints(),
                *constraints_of(self.guard(), self),
            ),
            reflections=self.reflections,
        )

    def unnarrowed(self) -> tuple[tuple[str, str], ...]:
        """The conjuncts of the guard that do not narrow :meth:`domain`."""
        return tuple(
            (_shown(part), why) for part, why in _unstated(self.guard(), self)
        )

    def loop_domain(self) -> Any:
        """The isl set of the enclosing loop nest with no guard applied."""
        return domain_set(
            self.inames,
            self.bounds,
            constraints=self.loop_constraints(),
            reflections=self.reflections,
        )

    def path_sets(
        self, path: Sequence[tuple[int, bool, Any]]
    ) -> tuple[tuple[Any, Any], ...]:
        """Each answer of ``path`` with the points its condition is asked at."""
        out: list[tuple[Any, Any]] = []
        for position, (_index, _value, term) in enumerate(path):
            before = self.guard_of(path[:position])
            points = domain_set(
                self.inames,
                self.bounds,
                constraints=(
                    *self.loop_constraints(),
                    *constraints_of(before, self),
                ),
                reflections=self.reflections,
            )
            out.append((term, points))
        return tuple(out)

    def record(
        self,
        assignee: Access,
        expr: Any,
        kind: str,
        where: str,
        source: Any = None,
        exactness: str | None = None,
        text: str = "",
    ) -> Stmt:
        """Append one statement instance family to the run being recorded."""
        self._note_held_reads(
            (assignee.indices, expr if source is None else source), where
        )
        if self._closed_scoped:
            self._check_scoped_live(assignee.array, where)
            for node in (assignee.indices, expr, self.guard()):
                if node is None:
                    continue
                for acc in accesses_in(node):
                    self._check_scoped_live(acc.array, where)
        escaped = self._escaped(assignee, expr, source)
        if escaped:
            cell = (
                _shown(_subscript(assignee.array, assignee.indices))
                if assignee.indices
                else assignee.array
            )
            loops = [self._closed[name] for name in sorted(escaped)]
            raise TraceError(_escaped_message(loops, f"the write to {cell}", where))
        guard = self.guard()
        stmt = Stmt(
            id=f"S{len(self.stmts)}",
            inames=self.inames,
            domain=self.domain(),
            assignee=assignee,
            expr=expr,
            kind=kind,
            guard=guard,
            where=where,
            order=(*self._path, self._position()),
            loop_domain=self.loop_domain() if guard is not None else None,
            unnarrowed=self.unnarrowed(),
            exactness=exactness if kind == "accumulate" else None,
            text=text,
            spelled=self.spelled(),
            unrolled=self.unrolled_in(expr if source is None else source),
        )
        self.stmts.append(stmt)
        parent = self.loops[-1].key if self.loops else None
        self._run.children.setdefault(parent, []).append(
            ("stmt", len(self._run.records))
        )
        self._run.records.append(
            _Record(
                key=self.site("stmt"),
                stmt=stmt,
                source=expr if source is None else source,
                path=self.path(),
                loops=tuple(self.loops),
            )
        )
        return stmt

    def note_call(
        self, call: Any, points: Callable[[Any], tuple[Any, Any, Any]]
    ) -> None:
        """Keep the record of a call the body made, for the runs to be joined."""
        self.calls.append(call)
        self._run.calls.append(_CallRecord(call, self.path(), points))

    def spelled(self) -> tuple[str, ...]:
        """The names the source gives the enclosing loops, outermost first."""
        names = tuple(loop.target or loop.iname for loop in self.loops)
        return names if len(set(names)) == len(names) else self.inames

    def unrolled_sum(self, value: Any, binder: str, count: int) -> None:
        """Note that ``value`` is a sum over a ``Fin`` of ``count``, term by term."""
        self.unrolled[id(value)] = (value, (binder, count))

    def note_let(self, value: Any) -> None:
        """Record ``value`` as explicitly bound by :func:`loopty.let`."""
        self.lets[id(value)] = value

    def unrolled_in(self, value: Any) -> tuple[tuple[str, int], ...]:
        """The ``(binder, count)`` of each unrolled sum ``value`` holds, in order."""
        if not self.unrolled:
            return ()
        found: list[tuple[str, int]] = []
        stack = [value]
        seen: set[int] = set()
        while stack:
            node = stack.pop()
            if id(node) in seen:
                continue
            seen.add(id(node))
            entry = self.unrolled.get(id(node))
            if entry is not None and entry[0] is node:
                found.append(entry[1])
            if isinstance(node, tuple | list):
                stack.extend(reversed(node))
            elif isinstance(node, EXPR_NODE_TYPES):
                stack.extend(reversed(init_args(node)))
        return tuple(dict.fromkeys(found))

    def _escaped(self, assignee: Access, expr: Any, source: Any = None) -> set[str]:
        """Loop variables a statement mentions that no loop around it binds."""
        return _loop_variables(
            (
                assignee,
                expr,
                source,
                self.guard(),
                self.bounds,
                tuple(loop.constraints for loop in self.loops),
            ),
            self._inames,
            bound=self.inames,
            reflections=self.reflections,
        )


def _integral(condition: Any, tracer: Tracer) -> bool:
    """Whether a comparison is of integers isl states: of its sides with ``<``."""
    from lanky.ir import Comparison

    probe = Comparison(condition.left, "<", condition.right)
    return all(text for _part, text, _why in _conjuncts(probe, tracer, ()))


def _negation(condition: Any, tracer: Tracer) -> Any:
    """``not condition``, as a guard says it."""
    from lanky.terms import Comparison, LogicalNot

    if isinstance(condition, LOGICAL_NOT_TYPES):
        return condition.child
    if isinstance(condition, COMPARISON_TYPES):
        if _integral(condition, tracer):
            return Comparison(
                condition.left, _COMPLEMENT[condition.operator], condition.right
            )
    return LogicalNot(condition)


def _while_message(condition: Any, where: str) -> str:
    """Why a ``while`` on a traced condition is refused."""
    at = f" at {where}" if where else ""
    return (
        f"the while loop{at} runs while {_shown(condition)}, a condition the "
        "trace computes: tracing runs the body once per branch, and a loop on "
        "such a condition has a branch at every pass, so its paths have no "
        "bound, and the compiled kernel has no loop of a size isl can state. "
        "Loop over a domain instead, 'for i in x.dom:', and put the condition "
        "on what the loop does: 'if condition:'"
    )


def _unending_message(condition: Any, where: str) -> str:
    """Why a run that asks without end is refused."""
    at = f" at {where}" if where else ""
    max_asks = _current_max_asks()
    return (
        f"the body asked for the truth of traced conditions more than {max_asks} "
        f"times in one run, the last {_shown(condition)}{at}: a loop that "
        "leaves only on such a condition, 'while True:' around 'if condition: "
        "break', has no bound the trace can see. Loop over a domain instead, "
        "'for i in x.dom:', with the condition on what the loop does"
    )


def _paths_message(name: str, tracer: Tracer) -> str:
    """Why a body with more paths than :data:`MAX_RUNS` is refused."""
    max_runs = _current_max_runs()
    asked = []
    for index, (condition, _where) in enumerate(tracer.conditions[:6]):
        summed = tracer.in_sums.get(index)
        if summed:
            binders, line = summed
            asked.append(
                f"{_shown(condition)} (inside the sum over "
                f"{', '.join(binders)} at {line})"
            )
        else:
            asked.append(_shown(condition))
    more = len(tracer.conditions) - len(asked)
    listed = ", ".join(asked) + (f" and {more} more" if more > 0 else "")
    sums = list(
        dict.fromkeys(
            f"the sum over {', '.join(binders)} at {line}"
            for binders, line in tracer.in_sums.values()
        )
    )
    summed = ""
    if sums:
        count = len(tracer.in_sums)
        summed = (
            f" {count} of them {'is' if count == 1 else 'are'} asked inside a "
            f"sum ({'; '.join(sums)}), where each one doubles the paths as "
            f"well; choose a value there with {_choice_hint()}."
        )
    return (
        f"{name} has more than {max_runs} paths through its branches, on the "
        f"conditions {listed}: tracing runs the body once per path, and every "
        "condition asked in sequence doubles the paths after it (k of them "
        f"make 2^k).{summed} Ask fewer: join conditions that go together into "
        "one ('if (a < 2) & (b < 1):' is one, where 'a < 2 and b < 1' is two), "
        "choose a value with a conditional expression rather than a block, or "
        "split the body into kernels"
    )


def _branch_in_sum_message(exc: BaseException) -> str:
    """Why a truth value a sum's generator asked for, other than its clause, is refused.
    """
    where = _body_location(exc)
    at = f" at {where}" if where else ""
    if _if_clause_question() is None:
        branch = "A sum's term does not branch on a value yet"
    else:
        branch = "A sum's generator asks for it where the trace cannot follow it"
    return (
        f"{exc}\n{branch}{at}. Write the choice as {_choice_hint()}, or put a "
        "condition on which points count in the generator's if clause: "
        "reduce_sum(t for k in D if c)."
    )


def _branch_message(name: str, exc: BaseException, path: str) -> str:
    """Why a branch of the body that raises is refused."""
    where = _body_location(exc)
    at = f" at {where}" if where else ""
    return (
        f"{name} raises {type(exc).__name__}: {exc}{at}, on the branch where "
        f"{path}. Natively that is an error at every point that takes the "
        "branch, and a compiled kernel cannot raise: check the inputs before "
        "the kernel is called, or make the branch compute a value"
    )
