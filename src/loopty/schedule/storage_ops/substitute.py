"""Producer substitution and definedness analysis methods on Schedule."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from pymbolic.mapper.substitutor import substitute

from loopty import _lazy_module
from loopty.schedule.dependences import (
    _accesses,
    _CarriedRead,
    _Dep,
    _same_cell,
    _scoped_indices,
    _union,
)
from loopty.schedule.helpers import (
    IllegalCast,
    _called_at,
    _cell_text,
    _computed_in,
    _not_pointwise,
)
from loopty.schedule.records import (
    Defined,
    _Definedness,
)
from loopty.schedule.space import (
    _embed,
)
from loopty.schedule.transforms import (
    _substituted_kernel,
)
from loopty.verify.isl_reading import declining_methods

if TYPE_CHECKING:
    import islpy as isl
    import loopy as lp

    from loopty.ir.term import Stmt
    from loopty.schedule import Schedule
    from loopty.verify import oracle as isl_oracle
else:
    isl: Any = _lazy_module("islpy", globals(), "isl")
    lp: Any = _lazy_module("loopy", globals(), "lp")
    isl_oracle: Any = _lazy_module("loopty.verify.oracle", globals(), "isl_oracle")

_lower: Any = _lazy_module("loopty.backends.lower", globals(), "_lower")


@declining_methods
class _ScheduleSubstituteMixin:
    def substitute(self, handle: Any) -> Schedule:
        """Compute an array the program makes where it is read, and store none of it."""
        if self._kernel is None:
            self._ensure_loopy()
        found = self._precomputed(handle)
        if found is not None:
            return self._recompute(handle, *found)
        text = f"substitute({handle!r})"
        recipe = ("substitute", (handle,), {})
        array = self._array(handle, text)
        term = self._term
        name = self._handles.name
        if array not in dict(term.temporaries) or array in dict(term.checks):
            what = (
                f"a parameter of {name}, which its caller passes and sees"
                if array in term.param_names
                else f"the flag of a checked point of {name}"
                if array in dict(term.checks)
                else f"no array of {name}"
            )
            raise ValueError(
                f"{text}: {handle!r} is {what}, and only an array the program "
                "makes with Arr.zeros_like or Arr.zeros is its own to store or not"
            )
        if array in self._substituted:
            raise ValueError(f"{text}: {handle!r} is substituted already")
        if array in self._windows:
            raise ValueError(
                f"{text}: {handle!r} is kept in a window, "
                f"{self._windows[array].placement}, and a window is computed once"
            )
        zeros = f"{array}.zeros"
        writers = [stmt for stmt in term.stmts if stmt.assignee.array == array]
        producers = [stmt for stmt in writers if stmt.id != zeros]
        if len(producers) != 1:
            which = (
                self._stmts_shown((stmt.id for stmt in producers), "and")
                if producers
                else "no statement"
            )
            raise ValueError(
                f"{text}: {handle!r} is written by {which}, and a substitution "
                "computes the value of the one statement that stores it"
            )
        (producer,) = producers
        why = _not_pointwise(producer, array, term, self._statement_names())
        if why is not None:
            raise ValueError(f"{text}: {why}")
        # The reads of the producer move to the readers, and a window is
        # decided over the reads where they are made (#229).
        windowed = sorted(
            {
                name
                for kind, name, _indices, _part in _accesses(producer, term)
                if kind == "read" and name in self._windows
            }
        )
        if windowed:
            # Rebuild an immediately preceding modulo window over the reads
            if len(windowed) == 1 and self._steps[-1][0] == "contract":
                from loopty.verify.storage_evidence import StorageOracle

                if self._storage_checkpoints:
                    checkpoint = self._storage_checkpoints[-1]
                    check = StorageOracle().establish(checkpoint.fact(self))
                    if (
                        checkpoint.request.array == windowed[0]
                        and checkpoint.result.evidence is not None
                        and check.status.value == "decided"
                    ):
                        prior = checkpoint.input_schedule
                        kept = self._steps[-1][1][0]
                        options = dict(self._steps[-1][2], registers=False)
                        return prior.substitute(handle).contract(
                            kept, checkpoint.request.placement, **options
                        )
            placement = self._windows[windowed[0]].placement
            kept = self._shown_array(windowed[0])
            raise ValueError(
                f"{text}: {self._stmts_shown([producer.id])} computes {handle!r} "
                f"from {kept}, which is kept in a window, {placement}, so "
                f"computing {handle!r} where it is read would read {kept} where "
                f"its slot may hold another cell; keep {kept} in a window or "
                f"compute {handle!r} where it is read, not both"
            )
        readers = [
            stmt
            for stmt in term.stmts
            if stmt not in writers
            and any(
                kind == "read" and name == array
                for kind, name, _indices, _part in _accesses(stmt, term)
            )
        ]
        if not readers:
            raise ValueError(
                f"{text}: nothing in {self._handles.name} reads {handle!r}"
            )
        # The dependences carried over are those of what the producer reads,
        taken = [stmt.id for stmt in readers if stmt.id in self._gone]
        # Through an array computed where it is read from arrays nothing in
        through = sorted(
            {
                name
                for kind, name, _indices, _part in _accesses(producer, term)
                if kind == "read"
                and name in self._substituted
                and not self._computed_from_inputs(name)
            }
        )
        names = {
            name
            for kind, name, _indices, _part in _accesses(producer, term)
            if kind == "read" and name in self._substituted
        }
        composed = False
        if (taken or names) and len(self._substituted) == 1:
            from loopty.verify.storage_input import (
                UnsupportedInput,
                check_substituted_kernel,
                composed_source,
            )

            try:
                check_substituted_kernel(self)
            except UnsupportedInput:
                # The previous read-only shortcut has no writable operands
                # whose versions could move. Keep it for its wider inputs.
                if taken or through:
                    raise
            else:
                if names and self._steps[-1][0] == "substitute":
                    # Resolve the downstream producer first. Then all of its
                    previous = self._substitution_input
                    if previous is not None:
                        earlier = self._steps[-1][1][0]
                        result = previous.substitute(handle).substitute(earlier)
                        # Keep the author's steps for display and retargeting.
                        # The cast records retain the checked version order.
                        result._steps = (*self._steps, recipe)
                        result._steps_at = (*self._steps_at, _called_at())
                        result._history = (*self._history, text)
                        result._substituted = (*self._substituted, array)
                        result._examples = self._examples
                        check_substituted_kernel(result)
                        return result
                if taken:
                    effective = composed_source(term, self._substituted)
                    readers = [
                        stmt
                        for stmt in effective.stmts
                        if stmt.id not in self._gone
                        and stmt.id != producer.id
                        and any(
                            k == "read" and name == array
                            for k, name, _, _ in _accesses(stmt, term)
                        )
                    ]
                    if not readers:
                        raise ValueError(
                            f"{text}: no composed consumer reads {handle!r}"
                        )
                    taken = []
                    composed = True
        if taken or through:
            how = (
                f"{self._stmts_shown(taken[:1])} reads {handle!r} and runs no more"
                if taken
                else f"{self._stmts_shown([producer.id])} reads "
                f"{self._shown_array(through[0])}, which is computed where it is "
                "read"
            )
            raise ValueError(
                f"{text}: {how}, after an earlier substitution; a substitution "
                "through two arrays is not done, so substitute only one of them"
            )

        # the zeros no read sees were dropped where the schedule was made, on
        # the fact a substitution asks, which it rests on as it stands
        unseen = None if composed else self._unseen.get(array)
        fact = unseen or self._definedness_fact(
            [producer], readers, array, text, recipe
        )
        if fact.status.value != "decided":
            raise IllegalCast(
                fact.provenance["reason"],
                witness=fact.provenance.get("witness"),
                fact=fact,
                instances=self._witnessed(fact.provenance.get("witness")),
            )
        gone = {stmt.id for stmt in writers}
        staged = self._clone()
        staged._substitution_input = self
        staged._substituted = (*self._substituted, array)
        staged._gone = self._gone | gone
        # The statements taken out have no instances left, and the loops
        layout = self._origin_layout
        removed = [
            _embed(self._domains[stmt_id], layout.index(stmt_id), layout)
            for stmt_id in sorted(gone)
        ]
        origin = self._origin
        for instances in removed:
            instances = instances.align_params(origin.get_space())
            origin = origin.align_params(instances.get_space()).subtract(instances)
        staged._origin = origin.coalesce()
        staged._deps, staged._within = self._carried_over(
            producer, gone, readers, array
        )
        staged._updates = tuple(
            dep
            for dep in self._updates
            if dep.source not in gone and dep.sink not in gone
        )
        # The dependences the schedule was checked against join the
        kept = (
            None
            if self._deps_total is None
            else self._deps_total.intersect_domain(staged._origin).intersect_range(
                staged._origin
            )
        )
        staged._deps_total = _union(
            relation
            for relation in (
                *(dep.relation for dep in staged._deps),
                *(() if kept is None or kept.is_empty() else (kept,)),
            )
        )
        staged._flow_note = (
            f"those of {term.name} with {array} computed where it is read: the "
            f"dependences of {', '.join(sorted(gone))} dropped, and those of "
            f"{self._stmt_shown(producer.id)}'s reads carried over to the reads "
            f"of {array}"
        )
        staged._reindex = self._reindex.intersect_domain(staged._origin)
        staged._instances = staged._reindex.range().coalesce()
        live = {
            loop
            for stmt_id, coords in self._layout.coords.items()
            if stmt_id not in staged._gone
            for loop in coords
        }
        staged._order = [loop for loop in self._order if loop in live]
        draft = staged._draft()
        if draft.kernel is not None:
            if composed:
                draft.kernel = lp.expand_subst(draft.kernel)
            ids = self._lowering.insn_ids
            removed = [
                ids[stmt.id]
                for stmt in writers
                if stmt.id == zeros and zeros not in self._gone
            ]
            kernel, reason = _substituted_kernel(
                draft.kernel,
                array,
                removed,
                ids[producer.id],
                _computed_in(term, producer),
            )
            draft.kernel = kernel
            if reason is not None:
                draft.unbuildable = reason
            draft.kernel = staged._ordered_by_dependences(draft)
        result = staged._commit(
            draft,
            text,
            recipe,
            leading=() if unseen is not None else (fact,),
            gone=frozenset(gone),
            substituted=(array, producer, tuple(readers)),
        )
        if composed:
            check_substituted_kernel(result)
        return result


    @property
    def substituted(self) -> tuple[str, ...]:
        """The arrays :meth:`substitute` computes where they are read, in order."""
        return self._substituted


    def _definedness_fact(
        self,
        producers: Sequence[Stmt],
        readers: Sequence[Stmt],
        array: str,
        text: str,
        recipe: tuple[str, tuple, dict],
        losing: str = "computing it again would not",
    ) -> Any:
        """The ``definedness`` fact of :meth:`substitute`, decided or refuted."""
        # led by the step, so that two steps' facts, a substitution's and a
        # window's after one fusion, read apart in a ledger that lists both
        stored_by = self._stmts_shown(producer.id for producer in producers)
        statement = (
            f"for {text}, every cell of {self._shown_array(array)} that "
            f"{self._handles.name} reads, {stored_by} has stored by the time it "
            "is read"
        )
        found = self._defined(producers, readers, array, losing)
        return self._fact(
            "definedness",
            statement,
            status=found.status,
            witness=found.witness,
            detail=found.detail,
            step=recipe,
            reason=f"{text} illegal: {found.why}" if found.why else "",
            about=array,
            term=found.term,
        )


    def _defined(
        self,
        producers: Sequence[Stmt],
        readers: Sequence[Stmt],
        array: str,
        losing: str,
    ) -> _Definedness:
        """The three questions of :meth:`_definedness_fact`, answered."""
        from loopty.ir.flow import definedness

        verdict = definedness(self._term, array, list(producers), readers)
        why = ""
        witness: Any = None
        detail = "every read of the array is of a cell the statement stores, after it"
        unproved = bool(getattr(verdict, "unproved", False))
        if verdict.ok is not True:
            witness = verdict.witness
            detail = verdict.detail
            # the statements by their text and line, as the detail names them
            said = verdict.detail
            why = (
                f"{said}, so the read would see the zeros the array was made "
                f"with, and {losing}"
                if verdict.ok is False and not unproved
                else said
            )
        else:
            ids = {producer.id for producer in producers}
            early = next(
                (
                    dep
                    for dep in self._deps
                    if dep.kind == "war"
                    and dep.array == array
                    and dep.sink in ids
                    and dep.window is None
                    # none where the sizes are as assumed
                    and not dep.relation.is_empty()
                ),
                None,
            )
            if early is not None:
                witness = self._pair_in(early.relation)
                (reader, coords), (writer, stored), params = witness
                cell = _cell_text(early.source_indices, coords, params)
                detail = (
                    f"{self._stmt_shown(reader)} reads {array} before "
                    f"{self._stmt_shown(writer)} stores it"
                )
                reading, storing = self._named((reader, coords), (writer, stored))
                why = (
                    f"{reading} reads {array}[{cell}] before {storing} stores it"
                    f"{self._sizes_shown(params)}, so the read sees the zeros "
                    f"the array was made with, and {losing}"
                )
            else:
                own = self._read_before_own_store(producers, readers, array)
                if own is not None:
                    witness, indices = own
                    (reader, coords), _same, params = witness
                    cell = _cell_text(indices, coords, params)
                    detail = (
                        f"{self._stmt_shown(reader)} reads {array} at the cell "
                        "it stores"
                    )
                    (reading,) = self._named((reader, coords))
                    why = (
                        f"{reading} reads {array}[{cell}], the cell it stores, "
                        f"before it stores it{self._sizes_shown(params)}, so "
                        f"the read sees the zeros the array was made with, and "
                        f"{losing}"
                    )
        if why and verdict.ok is True and len(producers) > 1:
            # A later write to this cell does not imply that the reader saw
            # zeros. Ask for a strictly earlier source writer at every read.
            claim = Defined(self._term, array, tuple(producers), tuple(readers))
            _places, _writers, found = claim.written_before()
            if found is not None:
                why, witness = "", None
                detail = "every cell read has a strictly earlier source writer"
        from loopty.verify.obligations import IslOnly

        is_undecided = verdict.ok is None or unproved
        return _Definedness(
            status=(
                "decided" if not why else "assumed" if is_undecided else "refuted"
            ),
            witness=witness,
            detail=detail,
            why=why,
            term=(
                None
                if is_undecided
                else Defined(self._term, array, tuple(producers), tuple(readers))
                if not why
                else IslOnly(
                    "isl refuted it with a read, which a counterexample of a "
                    "∀∃ claim cannot name for Lean"
                )
            ),
        )


    def _read_before_own_store(
        self, producers: Sequence[Stmt], readers: Sequence[Stmt], array: str
    ) -> tuple[tuple, tuple[Any, ...]] | None:
        """A producer's read of a cell its own instance stores, and the read's ind..."""
        term = self._term
        layout = self._origin_layout
        ids = {producer.id for producer in producers}
        for stmt in readers:
            if stmt.id not in ids:
                continue
            accesses = [
                (kind, indices)
                for kind, name, indices, _part in _accesses(stmt, term)
                if name == array
            ]
            for kind, read in accesses:
                if kind != "read":
                    continue
                for other, stored in accesses:
                    if other != "write" or len(stored) != len(read):
                        continue
                    pairs = _same_cell(
                        stmt,
                        stmt,
                        _scoped_indices(term, array, read),
                        _scoped_indices(term, array, stored),
                        layout,
                        self._params,
                    )
                    pairs = pairs.intersect(isl.Map.identity(pairs.get_space()))
                    origin = self._origin.align_params(pairs.get_space())
                    pairs = pairs.align_params(origin.get_space()).intersect_domain(
                        origin
                    )
                    if not pairs.is_empty():
                        return self._pair_in(pairs), read
        return None


    def _computed_from_inputs(self, array: str) -> bool:
        """Whether ``array``, computed where it is read, reads only what nothing w..."""
        term = self._term
        written = {stmt.assignee.array for stmt in term.stmts}
        return all(
            name not in written
            for stmt in term.stmts
            if stmt.id in self._gone and stmt.assignee.array == array
            for kind, name, _indices, _part in _accesses(stmt, term)
            if kind == "read"
        )


    def _carried_over(
        self, producer: Stmt, gone: set[str], readers: Sequence[Stmt], array: str
    ) -> tuple[tuple[_Dep, ...], tuple[_Dep, ...]]:
        """The dependences of the program once ``array`` is computed where it is r..."""
        term = self._term
        layout = self._origin_layout
        instances = self._origin
        params = set(self._params)
        identity = isl.Map.identity(instances.get_space().map_from_set())
        kept = [
            dep for dep in self._deps if dep.source not in gone and dep.sink not in gone
        ]
        within = [dep for dep in self._within if dep.source not in gone]
        stored = producer.assignee.indices
        reads = [
            (name, indices, part)
            for kind, name, indices, part in _accesses(producer, term)
            if kind == "read"
        ]
        writes = [
            (stmt, name, indices, part)
            for stmt in term.stmts
            if stmt.id not in gone
            for kind, name, indices, part in _accesses(stmt, term)
            if kind == "write"
        ]
        carried: list[_Dep] = []
        for reader in readers:
            for kind, name, at, part in _accesses(reader, term):
                if kind != "read" or name != array:
                    continue
                renaming = {
                    index.name: _lower._plain(value)
                    for index, value in zip(stored, at, strict=True)
                }
                to_producer = (
                    _same_cell(
                        reader,
                        producer,
                        _scoped_indices(term, array, at),
                        _scoped_indices(term, array, stored),
                        layout,
                        params,
                    )
                    .intersect_domain(instances)
                    .intersect_range(instances)
                )
                later = to_producer.apply_range(self._before)
                earlier = to_producer.apply_range(self._before.reverse())
                for read, indices, _producer_part in reads:
                    carried_read = _CarriedRead(producer.id, tuple(indices), tuple(at))
                    moved = tuple(
                        substitute(_lower._plain(index), renaming) for index in indices
                    )
                    for writer, written, cells, writer_part in writes:
                        if written != read or len(cells) != len(moved):
                            continue
                        same = (
                            _same_cell(
                                reader,
                                writer,
                                _scoped_indices(term, read, moved),
                                _scoped_indices(term, written, cells),
                                layout,
                                params,
                            )
                            .intersect_domain(instances)
                            .intersect_range(instances)
                        )
                        after = same.intersect(later).subtract(identity).coalesce()
                        if not after.is_empty():
                            carried.append(
                                _Dep(
                                    kind="war",
                                    array=read,
                                    source=reader.id,
                                    sink=writer.id,
                                    source_indices=moved,
                                    sink_indices=cells,
                                    relation=after,
                                    source_part=part,
                                    sink_part=writer_part,
                                    carried_read=carried_read,
                                    through=array,
                                )
                            )
                        before = same.intersect(earlier).subtract(identity).coalesce()
                        if not before.is_empty():
                            carried.append(
                                _Dep(
                                    kind="raw",
                                    array=read,
                                    source=writer.id,
                                    sink=reader.id,
                                    source_indices=cells,
                                    sink_indices=moved,
                                    relation=before.reverse(),
                                    source_part=writer_part,
                                    sink_part=part,
                                    carried_read=carried_read,
                                    through=array,
                                )
                            )
                        if writer is reader and part == "sum" and writer_part == "":
                            mine = same.intersect(identity)
                            if not mine.is_empty():
                                within.append(
                                    _Dep(
                                        kind="war",
                                        array=read,
                                        source=reader.id,
                                        sink=reader.id,
                                        source_indices=cells,
                                        sink_indices=cells,
                                        relation=mine.coalesce(),
                                        source_part="sum",
                                        sink_part="",
                                        carried_read=carried_read,
                                        through=array,
                                        within_read=moved,
                                    )
                                )
        return (*kept, *carried), tuple(within)

