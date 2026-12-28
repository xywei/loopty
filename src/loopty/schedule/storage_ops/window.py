"""Window contraction, clobber analysis, and storage-commit methods on Schedule."""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import pymbolic.primitives as prim
from lanky.ledger import fact_id

from loopty import _lazy_module
from loopty.ir import idx
from loopty.ir.expr import (
    SUBSCRIPT_TYPES,
    VAR_TYPES,
)
from loopty.schedule.buildable import (
    _GPU_TARGETS,
    _sum_priorities,
)
from loopty.schedule.dependences import (
    _accesses,
    _Dep,
    _grid_axis,
    _union,
)
from loopty.schedule.helpers import (
    IllegalCast,
    _call_text,
    _called_at,
    _cell_names,
    _cell_text,
    _joined,
    _slot_index,
    parallel_tag,
)
from loopty.schedule.records import (
    Step,
    Window,
    _Draft,
    _reindexing,
    _transformed,
    _with_priority,
)
from loopty.schedule.space import (
    _codegen_nests,
    _embed,
    _time_map,
)
from loopty.schedule.transforms import (
    _prepare_opencl_local,
    _stepped,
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
_backend: Any = _lazy_module("loopty.backends.backend", globals(), "_backend")


@declining_methods
class _ScheduleWindowMixin:
    def _align_window_zeros(self, handle: Any) -> Schedule:
        """Align each retained dense zero with its update, as a checked cast."""
        from loopty.verify import window as win

        text = f"initialize each cell of {handle!r} before its update"
        array = self._array(handle, text)
        sid = f"{array}.zeros"
        update = win.point_update(self._term, array)
        if update is None or sid not in self._layout.coords or sid in self._gone:
            return self
        if array in self._atomic:
            raise win.WindowError(
                f"{text}: atomic updates require a full array; keep {handle!r} whole"
            )
        refuse = f"{text}: the initialization and update need one dense translated axis"
        if self._kernel is None:
            raise win.WindowError(refuse)
        entry = self._kernel.default_entrypoint
        bindings = []
        for statement in (sid, update.id):
            coords = self._layout.coords[statement]
            insn = entry.id_to_insn.get(self._lowering.insn_ids[statement])
            lhs = getattr(insn, "assignee", None)
            if (
                len(coords) != 1 or not isinstance(lhs, SUBSCRIPT_TYPES)
                or lhs.aggregate != prim.Variable(array) or len(lhs.index_tuple) != 1
            ):
                raise win.WindowError(refuse)
            (axis,) = coords
            try:
                offset = idx.translation_offset(lhs.index_tuple[0], axis)
            except ValueError:
                raise win.WindowError(refuse) from None
            bindings.append((axis, offset))
        (own, zero), (axis, updated) = bindings
        if own == axis:
            return self
        shift = zero - updated
        move = _reindexing((own,), (axis,), [f"b0 = a0 + ({shift})"])
        keep = _reindexing((axis,), (axis,), ["b0 = a0"])
        pieces = {sid: move}
        for stmt_id, coords in self._layout.coords.items():
            if axis in coords:
                if coords != (axis,):
                    raise win.WindowError(refuse)
                pieces[stmt_id] = keep
        return self._moved(
            move, pieces, text, ("_align_window_zeros", (handle,), {}),
            renamed={own: axis},
        )


    def contract(
        self,
        handle: Any,
        placement: Any = None,
        *,
        registers: bool | None = None,
        memory: str = "auto",
        pad: int | Sequence[int] = 0,
    ) -> Schedule:
        """Keep an array the program makes in the cells live at once: a window."""
        if self._kernel is None:
            self._ensure_loopy()
        from loopty.verify import window as win

        if memory not in ("auto", "private", "local"):
            raise ValueError("contract memory must be 'auto', 'private' or 'local'")
        scratchpad = memory == "local"
        if scratchpad:
            from loopty.schedule.storage import UnsupportedStoragePlan

            if self.target not in _GPU_TARGETS:
                raise UnsupportedStoragePlan(
                    "work-group local storage requires OpenCL or CUDA"
                )
            if registers:
                raise UnsupportedStoragePlan(
                    "a scratchpad cannot use private shift registers"
                )
            if any((_grid_axis(tag, name) or "").startswith("l.")
                   for name, tag in self._tags.items()):
                raise UnsupportedStoragePlan(
                    "place the scratchpad before mapping work items"
                )
        array = self._array(handle, f"contract({handle!r})")
        term = self._term
        arrtype = term.array_types.get(array)
        # an array over a domain has the domain's points as its cells, one
        # index per binder (#244), and is stored in the box they span
        domain = None if arrtype is None else arrtype.domain
        rank = (
            0
            if arrtype is None
            else len(arrtype.axes)
            if domain is None
            else domain.ndim
        )
        head = f"contract({handle!r})"
        given = (
            None
            if placement is None
            else win.placement_of(placement, rank, array, head)
        )
        kwargs: dict[str, Any] = {}
        if registers is not None:
            kwargs["registers"] = registers
        if memory != "auto":
            kwargs["memory"] = memory
        explicit_pad = pad if (isinstance(pad, int) and pad != 0) or (
            isinstance(pad, tuple | list) and any(pad)
        ) else None
        if explicit_pad is not None:
            kwargs["pad"] = tuple(pad) if isinstance(pad, list) else pad
        elif not isinstance(pad, int) or isinstance(pad, bool) or pad < 0:
            # Validate invalid pad types/values eagerly (including bool or negative)
            if not (isinstance(pad, tuple | list) and all(
                isinstance(x, int) and not isinstance(x, bool) and x == 0 for x in pad
            )):
                win.normalize_pad(pad, 1, head)
        recipe = (
            "contract", (handle,) if given is None else (handle, given), kwargs
        )
        text = _call_text(recipe)
        if array in self._substituted:
            raise ValueError(
                f"{text}: {handle!r} is computed where it is read already, so no "
                "cell of it is kept"
            )
        if array in self._windows:
            raise ValueError(
                f"{text}: {handle!r} is kept in a window already, "
                f"{self._windows[array].placement}"
            )
        # Source expressions are expanded independently of Loopy's rules.
        composed = False
        for record in self._records:
            if record.substituted is None:
                continue
            _computed, through, _readers = record.substituted
            if any(
                kind == "read" and name == array
                for kind, name, _indices, _part in _accesses(through, term)
            ):
                from loopty.verify.storage_input import composed_source

                term = composed_source(self._term, self._substituted)
                composed = True
                if self._kernel is None or registers is True:
                    raise ValueError(f"{text}: composed reads require a modulo kernel")
                registers = False
                break
        producers, readers = win.preconditions(
            term,
            array,
            self._gone,
            text,
            self._stmt_shown,
            shown=self._shown_array,
            owner=self._handles.name,
        )
        if any(p.id == f"{array}.zeros" for p in producers):
            aligned = self._align_window_zeros(handle)
            if aligned is not self:
                return aligned.contract(handle, placement, **kwargs)
        statements = {
            *(producer.id for producer in producers),
            *(reader.id for reader in readers),
        }
        tagged = sorted(
            {
                loop
                for stmt_id in statements
                for loop in self._layout.coords[stmt_id]
                if parallel_tag(self._tags.get(loop, ""))
            }
            | {
                loop
                for loop, key in self._reductions.items()
                if key.rsplit(":", 1)[0] in statements
                and parallel_tag(self._tags.get(loop, ""))
            }
        )
        if tagged:
            tags = ", ".join(
                f"{self._shown(loop)} on {self._tags[loop]}" for loop in tagged
            )
            raise ValueError(
                f"{text}: {tags} runs its instances in no order, and a window is "
                f"taken over an order; contract {handle!r} before tagging, and the "
                "tag is then checked against the window"
            )
        # a loop a sum runs outside of orders none of its instances either
        # (see prioritize)
        outside = sorted(
            {
                loop
                for loops in self._outside.values()
                for loop in loops
                if any(loop in self._layout.coords[sid] for sid in statements)
            }
        )
        if outside:
            raise ValueError(
                f"{text}: a sum runs outside "
                f"{', '.join(self._shown(loop) for loop in outside)}, which then "
                f"orders none of its instances, and a window is taken over an "
                f"order; contract {handle!r} before prioritize"
            )

        # as for a substitution: the zeros dropped where the schedule was made
        unseen = None if composed else self._unseen.get(array)
        fact = unseen or self._definedness_fact(
            producers, readers, array, text, recipe, losing="a window would not"
        )
        if fact.status.value != "decided":
            raise IllegalCast(
                fact.provenance["reason"],
                witness=fact.provenance.get("witness"),
                fact=fact,
                instances=self._witnessed(fact.provenance.get("witness")),
            )

        layout = self._origin_layout
        width = layout.width
        writes = self._stores(producers, array)
        found = [
            access
            for access in win.accesses(term, array, readers)
            if access.kind == "read"
        ]
        reads = [
            win.uniform_access(
                access.stmt,
                layout.index(access.stmt.id),
                width,
                access.inames,
                access.domain,
                access.indices,
            )
            for access in found
        ]
        unordered = frozenset().union(*self._outside.values())
        time = _time_map(self._layout, self._order, self._tags, unordered)
        schedule = self._reindex.apply_range(time).intersect_domain(self._origin)
        before = win.earlier(schedule, self._origin)
        # A dense translated store has one possible writing instance per
        selected: list[isl.Map | None] = [None] * len(reads)
        versioned = (
            not writes.is_injective() and win.source_offsets(producers) is not None
        )
        if versioned:
            from loopty.ir.flow import schedule_of

            source = schedule_of(term)
            source, instances = win._aligned(source, self._origin)
            source = source.intersect_domain(instances)
            selected = [win.last_writers(read, writes, source) for read in reads]
        if domain is None:
            sizes = tuple(_lower._plain(size) for size in arrtype.axes)
            names = _cell_names(
                [p for p in producers if p.id != f"{array}.zeros"],
                rank, {*term.sizes, *term.param_names, *self._params},
            )
        else:
            # the box the domain's binders span, which the array is stored in
            sizes = tuple(_lower._plain(size) for size in domain.box())
            names = tuple(domain.names)

        def smallest() -> Any:
            """The window found along the order, or ``None``: none is smaller."""
            pairs = None
            for read, last in zip(reads, selected, strict=True):
                live = win.live_pairs(read, writes, before, selected=last)
                if pairs is None:
                    pairs = live
                else:
                    pairs, live = win._aligned(pairs, live)
                    pairs = pairs.union(live)
            found = win.infer(pairs, rank, sizes, names)
            if all(
                isinstance(slot, VAR_TYPES) for slot in found.slots
            ) and len(found.slots) == rank:
                return None
            return found

        if given is None:
            chosen = smallest()
            if chosen is None:
                raise ValueError(
                    f"{text}: every cell of {handle!r} is still to be read while "
                    "the others are stored, in the order as it stands, so no "
                    f"window is smaller than {handle!r}; fuse its readers with "
                    f"{self._stmts_shown((stmt.id for stmt in producers), 'and')} "
                    "first, so that fewer cells are live at once"
                )
        else:
            chosen = given
        from loopty.ir.flow import cell_set

        extents = win.extents_of(chosen, cell_set(arrtype), sizes, text, array)
        effective_pad = pad
        if (
            (isinstance(pad, int) and pad == 0)
            or (isinstance(pad, tuple | list) and not any(pad))
        ) and chosen.pad:
            effective_pad = chosen.pad
        pad_tuple = win.normalize_pad(effective_pad, len(extents), text)
        if any(pad_tuple) and registers:
            raise win.WindowError(
                f"{text}: pad= cannot be combined with registers=True"
            )
        # the step as it reads, the window it keeps the array in written out
        shown = _call_text(("contract", (handle, chosen), kwargs))
        literal = all(isinstance(extent, int) for extent in extents)
        window = Window(
            array=array,
            placement=chosen,
            extents=extents,
            producers=tuple(producers),
            readers=tuple(readers),
            schedule=self._first(),
            steps=self._records,
            private=not scratchpad and (literal or memory == "private"),
            scratchpad=scratchpad,
            versioned=versioned,
            pad=pad_tuple if any(pad_tuple) else (),
        )
        clobbered = self._clobbered(
            window, found, reads, writes, before, shown, selected
        )
        if clobbered is not None and given is not None:
            # the refusal names the fix: the window that keeps every read
            fix = (
                f"; no window of {handle!r} is smaller than {handle!r} in the "
                "order as it stands"
            )
            try:
                other = smallest()
            except (isl.Error, ValueError):  # the refusal stands without a fix
                other = given
            if other is not None and other != given:
                safe = self._clobbered(
                    dataclasses.replace(window, placement=other),
                    found,
                    reads,
                    writes,
                    before,
                    shown,
                    selected,
                )
                fix = (
                    f"; contract({handle!r}) finds the smallest window that keeps "
                    f"every read, {other}"
                    if safe is None
                    else ""
                )
            elif other is not None:
                fix = ""
            k, triple, message = clobbered
            clobbered = (k, triple, message + fix)
        facts = [] if unseen is not None else [fact]
        no_clobber = self._no_clobber_fact(window, clobbered, shown, recipe, fact)
        facts.append(no_clobber)
        if no_clobber.status.value != "decided":
            raise IllegalCast(
                no_clobber.provenance["reason"],
                witness=no_clobber.provenance.get("witness"),
                fact=no_clobber,
                instances=self._witnessed(no_clobber.provenance.get("witness")),
            )

        zeros = f"{array}.zeros"
        retains_zero = any(stmt.id == zeros for stmt in producers)
        gone = (
            {zeros} if not retains_zero and zeros in layout.coords
            and zeros not in self._gone else set()
        )
        staged = self._clone()
        staged._windows = {**self._windows, array: window}
        staged._gone = self._gone | gone
        origin = self._origin
        for stmt_id in sorted(gone):
            instances = _embed(self._domains[stmt_id], layout.index(stmt_id), layout)
            instances = instances.align_params(origin.get_space())
            origin = origin.align_params(instances.get_space()).subtract(instances)
        staged._origin = origin.coalesce()
        slots = self._slot_dependences(window, staged._origin, before)
        staged._deps = (
            *(
                dep
                for dep in self._deps
                if dep.source not in gone and dep.sink not in gone
            ),
            *slots,
        )
        staged._within = tuple(dep for dep in self._within if dep.source not in gone)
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
                *(() if kept is None or kept.is_empty() else (kept,)),
                *(dep.relation for dep in slots),
            )
        )
        staged._flow_note = (
            f"{self._flow_note}; with {array} kept in a window, the pairs of "
            "accesses to one of its slots, in the order they ran when it was taken"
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
        checkpoint = None
        if composed:
            draft.kernel = lp.expand_subst(draft.kernel)
        if draft.kernel is not None:
            from loopty.verify.storage_evidence import StorageCheckpoint
            from loopty.verify.storage_input import InputEvidence

            ids = self._lowering.insn_ids
            request = _backend.WindowRequest(
                kernel=draft.kernel,
                array=array,
                removed=tuple(ids[stmt_id] for stmt_id in sorted(gone)),
                placement=chosen,
                extents=tuple(extents),
                private=window.private,
                scratchpad=window.scratchpad,
                target=self._target,
                registers=registers,
                producers=tuple(ids[producer.id] for producer in producers),
                shown={insn: self._stmt_shown(sid) for sid, insn in ids.items()},
                strides=frozenset(self._strides),
                nest=tuple(
                    loop for loop in staged._order
                    if loop in self._layout.coords[producers[0].id]
                ),
                description=shown,
                pad=window.pad,
            )
            result = _backend.lower_window(request)
            from loopy.tools import LoopyKeyBuilder

            input_key = LoopyKeyBuilder()(request.kernel)
            reading = fact_id("trace-faithful", **self._definition)
            input_record = InputEvidence.capture(self, request, reading)
            if composed:
                # An accepted composition binds the effective typed source
                # to the actual expanded instructions and the modulo rewrite.
                input_record.verify(self._term, request, self)
                if result.evidence is None:
                    raise ValueError(
                        f"{text}: cannot verify modulo rewrite of moved reads"
                    )
                result.evidence.verify(request, result.kernel)
            input_id = self._fact_id(
                "storage-input", self._steps, input_record.key or input_key
            )
            checkpoint = StorageCheckpoint(
                request=request,
                result=result,
                source=self._term,
                prerequisites=(
                    fact.id, no_clobber.id,
                    reading, input_id,
                    *self._assumption_ids,
                ),
                input_record=input_record, input_schedule=self, input_id=input_id,
                identifier=self._fact_id(
                    "storage-correspondence", (*self._steps, recipe),
                    LoopyKeyBuilder()((
                        input_key, input_id, result.kernel,
                        None if result.evidence is None else (
                            result.evidence.request_key,
                            result.evidence.schema,
                            result.evidence.versions,
                        ),
                    )),
                ),
                where=_called_at() or self._kernel_where(),
                owner=self._term.name,
            )
            draft.kernel = result.kernel
            if result.reason is not None:
                draft.unbuildable = result.reason
            draft.kernel = staged._ordered_by_dependences(draft)
        out = staged._commit_storage(
            draft, shown, recipe, facts, gone=frozenset(gone), window=window
        )
        if checkpoint is not None:
            out._storage_checkpoints = (
                *out._storage_checkpoints, checkpoint.bind(out),
            )
        return out


    def scheduled_facts(self, *, precise: bool = False) -> tuple[Any, ...]:
        """Opt-in evidence for execution order in the actual linearized kernel."""
        from lanky.check import establish
        from lanky.plugins import registry

        from loopty.verify.execution_evidence import SequentialScheduleCheck

        registry.load_entry_points()
        check = SequentialScheduleCheck.capture(self, precise=precise)
        return (establish(check.fact()),)


    def storage_facts(self, *, include_inputs: bool = False) -> tuple[Any, ...]:
        """Opt-in facts about retained storage phases, rechecked when requested."""
        from lanky.check import establish
        from lanky.plugins import registry

        registry.load_entry_points()
        facts = [
            establish(checkpoint.fact(self)) for checkpoint in self._storage_checkpoints
        ]
        if include_inputs:
            contracts = {}
            for checkpoint in self._storage_checkpoints:
                facts.append(establish(checkpoint.input_fact(self)))
                caller = checkpoint.caller_fact()
                contracts[caller.id] = caller
            facts.extend(contracts.values())
        return tuple(facts)


    @property
    def windows(self) -> dict[str, Any]:
        """The arrays :meth:`contract` keeps in a window, and each window."""
        return dict(self._windows)


    def _stores(self, producers: Sequence[Stmt], array: str) -> isl.Map:
        """``{ instance -> [cell] }``: the cells of ``array`` ``producers`` store."""
        from loopty.verify import window as win

        layout = self._origin_layout
        out: isl.Map | None = None
        for producer in producers:
            stores = win.uniform_access(
                producer,
                layout.index(producer.id),
                layout.width,
                producer.inames,
                producer.domain,
                producer.assignee.indices,
            )
            if out is None:
                out = stores
            else:
                out, stores = win._aligned(out, stores)
                out = out.union(stores)
        assert out is not None, f"nothing stores {array}"
        return out.coalesce()


    def _clobbered(
        self,
        window: Window,
        found: Sequence[Any],
        reads: Sequence[isl.Map],
        writes: isl.Map,
        before: isl.Map,
        text: str,
        selected: Sequence[isl.Map | None],
    ) -> tuple[Any, tuple, str] | None:
        """The first read whose slot is overwritten before it, or ``None``."""
        from loopty.verify import window as win

        mapping = window.placement.isl_map()
        for k, (access, read, last) in enumerate(
            zip(found, reads, selected, strict=True)
        ):
            bad = win.clobbers(read, writes, mapping, before, selected=last)
            if bad.is_empty():
                continue
            triple = self._triple_in(bad)
            (reader, at), (stored_by, stored), (writer, other), params = triple
            by_id = {producer.id: producer for producer in window.producers}
            producer = by_id[stored_by]
            # the cell the read reads is the one the producer stored, named
            # so where the read is in a sum, whose binders isl does not give
            cell = _cell_text(producer.assignee.indices, stored, params)
            theirs = _cell_text(by_id[writer].assignee.indices, other, params)
            slot = "its slot"
            try:
                from loopty.ir.expr import eval_expr

                values = [
                    eval_expr(index, {**params, **stored})
                    for index in producer.assignee.indices
                ]
                found_slot = [
                    eval_expr(expr, {}) for expr in window.placement.at(values)
                ]
                slot = "slot " + _slot_index(found_slot)
            except Exception:  # noqa: BLE001 - the slot is said in words then
                pass
            reading, storing, overwriting = self._named(
                (reader, at), (producer.id, stored), (writer, other)
            )
            message = (
                f"{text} illegal: {reading} reads {window.array}[{cell}], which "
                f"{storing} stored in {slot}, after {overwriting} stored "
                f"{window.array}[{theirs}] there"
                f"{self._sizes_shown(params)}"
            )
            if (stored_by, stored) == (writer, other):
                message = (
                    f"{text} illegal: {reading} reads {window.array}[{cell}] before "
                    f"its selected source writer {storing} runs"
                    f"{self._sizes_shown(params)}"
                )
            return k, triple, message
        return None


    def _triple_in(self, relation: isl.Map) -> tuple:
        """One ``r -> [w -> w']`` of ``relation``, each instance named, with sizes."""
        bad = self._at_hint(relation)
        n_params = bad.dim(isl.dim_type.param)
        points = bad.wrap().flatten()
        if n_params:
            points = points.move_dims(
                isl.dim_type.set, 0, isl.dim_type.param, 0, n_params
            )
        point = isl_oracle.sample_point(points)
        if point is None:  # pragma: no cover - the relation is known to be non-empty
            return ()
        params = dict(
            zip(bad.get_var_names(isl.dim_type.param), point[:n_params], strict=False)
        )
        width = self._origin_layout.width + 1
        values = point[n_params:]
        return (
            self._name_instance(values[:width]),
            self._name_instance(values[width : 2 * width]),
            self._name_instance(values[2 * width : 3 * width]),
            params,
        )


    def _no_clobber_fact(
        self,
        window: Window,
        clobbered: tuple[Any, tuple, str] | None,
        text: str,
        recipe: tuple[str, tuple, dict],
        definedness: Any,
    ) -> Any:
        """The ``no-clobber`` fact of a window, decided or refuted with its triple."""
        from loopty.verify import window as win

        shown = self._shown_array(window.array)
        kept = win.statement_text(window.array, window.placement, window.extents)
        statement = (
            f"no read of {shown} sees its slot overwritten after {text}: "
            f"{shown}{kept[len(window.array):]}"
        )
        if clobbered is None:
            return self._fact(
                "no-clobber",
                statement,
                status="decided",
                witness=None,
                detail=(
                    "each read sees the last source writer at its cell, with "
                    "no intervening store to its physical slot"
                    if window.versioned else
                    "no instance stores another cell into a slot between the "
                    "write of a cell and a read of it"
                ),
                step=recipe,
                about=window.array,
                rests_on=(definedness.id,),
                term=window,
            )
        k, triple, message = clobbered
        refused = dataclasses.replace(window, refusal=(k, triple), refuted=True)
        return self._fact(
            "no-clobber",
            statement,
            status="refuted",
            witness=triple,
            detail=(
                "a read misses its last source value in the physical slot"
                if window.versioned else
                "a read sees its slot overwritten by another cell"
            ),
            step=recipe,
            reason=message,
            about=window.array,
            rests_on=(definedness.id,),
            term=refused,
        )


    def _slot_dependences(
        self, window: Window, instances: isl.Set, before: isl.Map
    ) -> tuple[_Dep, ...]:
        """The pairs of accesses to one slot of ``window``, as dependences."""
        from loopty.verify import window as win

        layout = self._origin_layout
        width = layout.width
        mapping = window.placement.isl_map()
        found = win.window_accesses(self._term, window)
        relations = [
            win.uniform_access(
                access.stmt,
                layout.index(access.stmt.id),
                width,
                access.inames,
                access.domain,
                access.indices,
            )
            for access in found
        ]
        identity = isl.Map.identity(instances.get_space().map_from_set())
        out: list[_Dep] = []
        for a, first in zip(found, relations, strict=True):
            for b, second in zip(found, relations, strict=True):
                if a.kind == "read" and b.kind == "read":
                    continue
                pairs, order, same, within = win._aligned(
                    win.same_slot(first, second, mapping), before, identity, instances
                )
                relation = (
                    pairs.intersect(order)
                    .subtract(same)
                    .intersect_domain(within)
                    .intersect_range(within)
                    .coalesce()
                )
                if relation.is_empty():
                    continue
                kind = {
                    ("write", "read"): "raw",
                    ("read", "write"): "war",
                    ("write", "write"): "waw",
                }[a.kind, b.kind]
                out.append(
                    _Dep(
                        kind=kind,
                        array=window.array,
                        source=a.stmt.id,
                        sink=b.stmt.id,
                        source_indices=a.indices,
                        sink_indices=b.indices,
                        relation=relation,
                        source_part=a.part,
                        sink_part=b.part,
                        window=window.placement,
                    )
                )
        return tuple(out)


    def _commit_storage(
        self,
        draft: _Draft,
        text: str,
        recipe: tuple[str, tuple, dict],
        facts: list[Any],
        gone: frozenset[str] = frozenset(),
        window: Window | None = None,
    ) -> Schedule:
        """Record a step that keeps an array otherwise and moves no instance."""
        unordered = frozenset().union(*draft.outside.values())
        record = Step(
            text=text,
            recipe=recipe,
            old=dict(self._layout.coords),
            new=dict(self._layout.coords),
            maps={},
            isl_maps={},
            order=tuple(draft.order),
            tags=dict(draft.tags),
            parent=self,
            assumptions=self._assumptions,
            gone=gone,
            window=window,
            exchange=self._records[-1].exchange if self._records else (),
            unordered=unordered,
        )
        loops = self._moved_loops(draft, text)
        draft.shown = functools.partial(self._shown, loops=loops)
        other = self._clone()
        other._loops = loops
        other._kernel = _transformed(
            draft.kernel,
            _with_priority,
            [
                *_codegen_nests(self._layout, draft).values(),
                *_sum_priorities(draft),
            ],
        )
        other._code, other._strides = _stepped(other._kernel, draft.order, draft.tags)
        if self._target in _GPU_TARGETS:
            other._code = _prepare_opencl_local(other._code)
        other._history = (*self._history, text)
        other._steps = (*self._steps, recipe)
        other._step_texts = (*self._step_texts, self._call_text_cached(recipe))
        other._steps_at = (*self._steps_at, _called_at())
        other._records = (*self._records, record)
        other._facts = (*self._facts, *facts)
        other._buildable_pending = (self, draft, text, recipe, tuple(facts), len(facts))
        other._bind_exchange(unchanged_order_from=self)
        return other


    def _drop_unseen_zeros(self) -> None:
        """Take out the zeros of each array the program makes that no read sees."""
        from lanky.ledger import Fact, Status

        term = self._term
        checks = dict(term.checks)
        name = self._handles.name
        gone: set[str] = set()
        for array, _typ in term.temporaries:
            zeros = f"{array}.zeros"
            if array in checks or zeros not in self._layout.coords:
                continue
            producers = [
                stmt
                for stmt in term.stmts
                if stmt.assignee.array == array and stmt.id != zeros
            ]
            readers = [
                stmt
                for stmt in term.stmts
                if stmt.id != zeros
                and any(
                    kind == "read" and touched == array
                    for kind, touched, _indices, _part in _accesses(stmt, term)
                )
            ]
            if not producers or not readers:
                continue
            found = self._defined(producers, readers, array, "they are kept")
            if found.status != "decided":
                self._kept[array] = (found.status, found.why)
                continue
            shown = self._shown_array(array)
            stored_by = self._stmts_shown(producer.id for producer in producers)
            self._unseen[array] = Fact(
                id=fact_id(
                    "definedness", **self._definition, detail=f"zeros:{array}"
                ),
                kind="definedness",
                statement=(
                    f"every cell of {shown} that {name} reads, {stored_by} has "
                    f"stored by the time it is read, so {name} runs without "
                    f"the zeros {shown} is made with"
                ),
                term=found.term,
                status=Status.DECIDED,
                decided_by="isl",
                provenance={
                    "oracle": "isl",
                    "detail": found.detail,
                    "dependences": self._flow_note,
                    "array": array,
                },
                where=term.stmt(zeros).where or self._kernel_where(),
                owner=term.name,
            )
            gone.add(zeros)
        if not gone:
            return
        layout = self._layout
        origin = self._origin
        for stmt_id in sorted(gone):
            instances = _embed(self._domains[stmt_id], layout.index(stmt_id), layout)
            instances = instances.align_params(origin.get_space())
            origin = origin.align_params(instances.get_space()).subtract(instances)
        self._gone = frozenset(gone)
        self._origin = origin.coalesce()
        self._instances = self._origin
        self._reindex = self._reindex.intersect_domain(self._origin)
        self._deps = tuple(
            dep for dep in self._deps if dep.source not in gone and dep.sink not in gone
        )
        self._updates = tuple(
            dep
            for dep in self._updates
            if dep.source not in gone and dep.sink not in gone
        )
        self._within = tuple(dep for dep in self._within if dep.source not in gone)
        if self._deps_total is not None:
            self._deps_total = self._deps_total.intersect_domain(
                self._origin
            ).intersect_range(self._origin)
        arrays = _joined(sorted(self._shown_array(array) for array in self._unseen))
        self._flow_note = (
            f"{self._flow_note}; without the zeros of {arrays}, which no read sees"
        )
        live = {
            loop
            for stmt_id, coords in layout.coords.items()
            if stmt_id not in gone
            for loop in coords
        }
        self._order = [loop for loop in self._order if loop in live]
        self._facts = tuple(self._unseen.values())
        if self._lowering is None or self._kernel is None:
            return
        ids = self._lowering.insn_ids
        removed = {ids[stmt_id] for stmt_id in gone}
        entry = self._kernel.default_entrypoint
        loops = {
            loop
            for insn in entry.instructions
            if insn.id in removed
            for loop in insn.within_inames
        }
        kernel = lp.remove_instructions(self._kernel, removed)
        kernel = lp.remove_unused_inames(kernel, loops)
        # and the zeros' nest from the lowering's priorities, which loopy
        # refuses with a loop it does not know
        entry = kernel.default_entrypoint
        left = entry.all_inames()
        self._kernel = _with_priority(
            kernel,
            [
                [loop for loop in nest if loop in left]
                for nest in entry.loop_priority
            ],
        )
        self._code = self._kernel


    def _kept_zeros_hint(self, array: str, axis: str) -> str:
        """Why the zeros of ``array`` run on every work item of ``axis``, and the..."""
        shown = self._shown_array(array)
        placed = (
            f". The zeros {shown} is made with run on the work item that stores "
            f"each cell only where every statement that stores {shown} stores "
            f"it along a loop of its own on {axis}, and none does here"
        )
        status, why = self._kept.get(array, ("", ""))
        if status == "refuted":
            return (
                f"{placed}; and {why}: store every cell a call reads in a call "
                "before it, and they are dropped"
            )
        if status == "assumed":
            return (
                f"{placed}; and they are kept, since isl cannot tell that no "
                f"read sees them: {why}"
            )
        return placed

