"""Witness extraction, crossing diagnostics, refusal rendering, and facts."""

from __future__ import annotations

import dataclasses
import itertools
from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from loopty import _lazy_module
from loopty.ir.source import instances_text
from loopty.schedule.dependences import (
    _OTHER_WORK_ITEM,
    _apart,
    _Dep,
    _union,
    _widened,
    _WorkItems,
    _zeros_ids,
)
from loopty.schedule.helpers import (
    _PAIRS_ASKED,
    _at_sizes,
    _called_at,
    _cell_text,
    _sizes_text,
    _slot_pair_text,
    _subscript_text,
    parallel_tag,
)
from loopty.schedule.records import (
    _GPU_TARGETS,
    _Draft,
    _WorkItemRefusal,
)
from loopty.verify.isl_reading import declining_methods

if TYPE_CHECKING:
    import islpy as isl

    from loopty.ir.term import Stmt
    from loopty.verify import oracle as isl_oracle
else:
    isl: Any = _lazy_module("islpy", globals(), "isl")
    isl_oracle: Any = _lazy_module("loopty.verify.oracle", globals(), "isl_oracle")


@declining_methods
class _ScheduleWitnessMixin:
    def _first_violation(
        self, schedule: isl.Map, deps: Sequence[_Dep] | None = None
    ) -> tuple[_Dep, tuple, str, Any] | None:
        """The first dependence the new order runs backwards, with its witness."""

        def backwards() -> Iterator[tuple[_Dep, isl.Map, str]]:
            for dep in self._deps if deps is None else deps:
                verdict = isl_oracle.is_monotone(schedule, dep.relation)
                if not verdict.ok and not verdict.unproved:
                    yield dep, self._violating(schedule, dep), verdict.detail

        return self._first_named(backwards())

    def _first_named(
        self, backwards: Iterable[tuple[_Dep, isl.Map, str]]
    ) -> tuple[_Dep, tuple, str, Any] | None:
        """The dependence run backwards that a refusal names, with its witness."""
        deferred: list[tuple[_Dep, isl.Map, str]] = []
        for dep, violating, detail in backwards:
            if not _widened(dep):
                return dep, self._pair_in(violating), detail, None
            real = self._real_pair(dep, violating, drawn=False)
            if real is not None:
                return dep, real[0], detail, real[1]
            deferred.append((dep, violating, detail))
        for dep, violating, detail in deferred:
            real = self._real_pair(dep, violating, drawn=True)
            if real is not None:
                return dep, real[0], detail, real[1]
        if deferred:
            dep, violating, detail = deferred[0]
            return dep, self._pair_in(violating), detail, None
        return None

    def _violating(self, schedule: isl.Map, dep: _Dep) -> isl.Map:
        """The pairs of ``dep`` that ``schedule`` runs the other way round."""
        relation = dep.relation.subtract(
            isl.Map.identity(dep.relation.get_space().domain().map_from_set())
        )
        timed = relation.apply_domain(schedule).apply_range(schedule)
        lex = isl.Map.lex_lt(timed.get_space().domain())
        violating_times = timed.subtract(lex)
        inverse = schedule.reverse()
        return (
            violating_times.apply_domain(inverse)
            .apply_range(inverse)
            .intersect(relation)
        )

    def _witness(self, schedule: isl.Map, dep: _Dep) -> tuple:
        """A concrete violating pair, with the size parameters instantiated."""
        return self._pair_in(self._violating(schedule, dep))

    def _concurrent_updates(
        self,
        text: str,
        schedule: isl.Map,
        reindex: isl.Map,
        work: _WorkItems | None,
        draft: _Draft,
        *,
        exchanges: set[str] | None = None,
    ) -> tuple[str, tuple, str, str, str] | None:
        """Updates of one cell the step runs at the same time, or reorders."""
        if not self._updates:
            return None
        same = schedule.apply_range(schedule.reverse())
        offending: list[tuple[_Dep, list[tuple[str | None, isl.Map]]]] = []
        for dep in self._updates:
            relation = dep.relation
            timed = relation.apply_domain(schedule).apply_range(schedule)
            later = isl.Map.lex_gt(timed.get_space().domain())
            reordered = not timed.intersect(later).is_empty()
            together = relation.intersect(same)
            apart: list[tuple[str, isl.Map]] = []
            if work is not None:
                src_idx = self._layout.index(dep.source)
                sink_idx = self._layout.index(dep.sink)
                for axis in work.axes:
                    if (
                        exchanges
                        and dep.array in exchanges
                        and axis.startswith("l.")
                        and dep.source != dep.sink
                    ):
                        continue
                    crossing = relation.intersect(
                        _apart(
                            reindex,
                            work.placed("", axis),
                            source_index=src_idx,
                            sink_index=sink_idx,
                        )
                    )
                    if not crossing.is_empty():
                        apart.append((axis, crossing))
            concurrent = not together.is_empty() or bool(apart)
            if concurrent and dep.array not in draft.atomic:
                ways: list[tuple[str | None, isl.Map]] = list(apart)
                if not together.is_empty():
                    ways.append((None, together))
                offending.append((dep, ways))
                continue
            if concurrent:
                draft.concurrent.add(dep.array)
            if (concurrent or reordered) and (
                dep.source not in self._term.integer_accumulations
                or dep.sink not in self._term.integer_accumulations
            ):
                draft.reassoc.add(dep.array)
        if offending:
            return self._render_concurrent(text, offending, draft, work)
        return None

    def _render_concurrent(
        self,
        text: str,
        offending: Sequence[tuple[_Dep, Sequence[tuple[str | None, isl.Map]]]],
        draft: _Draft,
        work: _WorkItems | None,
    ) -> tuple[str, tuple, str, str, str]:
        """The refusal of two updates of one cell that a step runs at once."""
        chosen: tuple[_Dep, Sequence[tuple[str | None, isl.Map]], Any] | None = None
        for drawn in (False, True):
            for dep, ways in offending:
                if not _widened(dep):
                    if not drawn:
                        chosen = (dep, ways, None)
                        break
                    continue
                real = self._real_pair(
                    dep, *(relation for _, relation in ways), drawn=drawn
                )
                if real is not None:
                    chosen = (dep, ways, real)
                    break
            if chosen is not None:
                break
        if chosen is None:
            dep, ways = offending[0]
            chosen = (dep, ways, None)
        dep, ways, real = chosen
        axis, violating = ways[0]
        found = None
        if real is not None:
            witness, found = real
            axis = ways[found.relation][0]
        else:
            witness = self._pair_in(violating)
        (source_id, source_coords), (sink_id, sink_coords), params = witness
        cell, at, note = self._cell_and_sizes(dep, source_coords, params, found)
        oracle = "isl" if found is None else "native"
        if axis is None:
            loops = []
            for stmt_id in dict.fromkeys((source_id, sink_id)):
                for name in draft.coords.get(stmt_id, ()):
                    tag = draft.tags.get(name, "")
                    shown = f"{draft.show(name)} ({tag})"
                    if parallel_tag(tag) and shown not in loops:
                        loops.append(shown)
            how = (
                f"the {'loop' if len(loops) == 1 else 'loops'} "
                f"{' and '.join(loops)} {'leaves' if len(loops) == 1 else 'leave'} "
                "them in no order"
            )
        else:
            assert work is not None
            names = [
                draft.show(name)
                for name in dict.fromkeys(
                    (work.loops[source_id][axis], work.loops[sink_id][axis])
                )
                if name is not None
            ]
            how = (
                f"the {'loop' if len(names) == 1 else 'loops'} "
                f"{' and '.join(names) or 'of the statements'} on {axis} "
                f"{'runs' if len(names) == 1 else 'run'} them on two work items"
            )
        first, second = self._named(
            (source_id, source_coords), (sink_id, sink_coords)
        )
        if second.startswith("the same statement at "):
            # one statement's two instances: R[...] = ... (f.py:3) at c=0
            # and at c=1
            second = second.removeprefix("the same statement ")
        message = (
            f"{text} illegal: {first} and {second} both update {cell}{at}, and "
            f"{how}, so one can overwrite what the other added; make the "
            f"updates atomic, with atomic({draft.show_array(dep.array)}) before "
            f"this step{note}"
        )
        detail = f"two updates of {draft.show_array(dep.array)} run at the same time"
        return message, witness, detail, oracle, dep.array

    def _real_pair(
        self, dep: _Dep, *violating: isl.Map, drawn: bool | None = None
    ) -> tuple[tuple, Any] | None:
        """A pair of ``violating`` that touches one cell on an example input."""
        if not _widened(dep):
            return None
        from loopty.verify.faithful import carried_collisions, collisions

        kinds = {
            "raw": ("write", "read"),
            "war": ("read", "write"),
            "waw": ("write", "write"),
            "update": ("write", "write"),
        }[dep.kind]

        def wanted(first: Any, second: Any) -> bool:
            return (first.stmt, second.stmt) == (dep.source, dep.sink) and (
                first.kind,
                second.kind,
            ) == kinds

        for logged in self._example_logs(drawn):
            fixed = [_at_sizes(relation, logged.sizes) for relation in violating]
            found_pairs = (
                carried_collisions(self._term, logged, dep)
                if dep.through else collisions(self._term, logged, dep.array, wanted)
            )
            for found in itertools.islice(found_pairs, _PAIRS_ASKED):
                for position, relation in enumerate(fixed):
                    if self._holds(relation, found.first, found.second):
                        witness = (
                            (found.first[0], dict(found.first[1])),
                            (found.second[0], dict(found.second[1])),
                            dict(logged.sizes),
                        )
                        return witness, dataclasses.replace(found, relation=position)
        return None

    def _holds(
        self,
        relation: isl.Map,
        first: tuple[str, Mapping[str, int]],
        second: tuple[str, Mapping[str, int]],
    ) -> bool:
        """Whether ``relation``, at an input's sizes, holds of two instances."""
        layout = self._origin_layout
        ctx = relation.get_ctx()

        def point(space: Any, instance: tuple[str, Mapping[str, int]]) -> Any:
            stmt_id, coords = instance
            values = [layout.index(stmt_id), *coords.values()]
            values += [0] * (layout.width + 1 - len(values))
            out = isl.Set.universe(space)
            for position, value in enumerate(values):
                out = out.fix_val(
                    isl.dim_type.set, position, isl.Val.int_from_si(ctx, int(value))
                )
            return out

        try:
            pairs = relation.intersect_domain(
                point(relation.domain().get_space(), first)
            ).intersect_range(point(relation.range().get_space(), second))
            return not pairs.is_empty()
        except isl.Error:
            return False

    def _example_logs(self, drawn: bool | None = None) -> Iterator[Any]:
        """What the term touched on each example input, logged once."""
        cache = self._logged
        if "logs" not in cache:
            cache["logs"] = self._log_inputs()
        for logged, sampled in cache["logs"]:
            if drawn is None or drawn == sampled:
                yield logged

    def _log_inputs(self) -> list[tuple[Any, bool]]:
        """Each input of :meth:`_example_logs`, logged, and whether it was drawn."""
        from loopty.ir.interpret import interpret
        from loopty.verify.faithful import (
            MAX_INSTANCES,
            Logged,
            _copy,
            _inputs,
            _sizes_of,
        )

        sources: list[tuple[str, Any, bool]] = []
        if self._examples is not None:
            sources.append(
                ("the schedule's example inputs", dict(self._examples), False)
            )
        if hasattr(self._source, "fn"):
            try:
                for label, arguments, record in _inputs(self._source, self._term):
                    if not isinstance(arguments, str):
                        sources.append((label, arguments, record is not None))
            except Exception:  # noqa: BLE001 - an input not made is passed over
                pass
        logs: list[tuple[Any, bool]] = []
        for label, arguments, sampled in sources:
            log: list[Any] = []
            copies = {name: _copy(value) for name, value in arguments.items()}
            try:
                with np.errstate(all="ignore"):
                    interpret(self._term, copies, limit=MAX_INSTANCES, log=log)
            except Exception:  # noqa: BLE001 - an input not interpreted is passed over
                continue
            logs.append((Logged(label, _sizes_of(self._term, arguments), log), sampled))
        return logs

    def _pair_in(self, relation: isl.Map) -> tuple:
        """One pair of instances ``relation`` holds, named, and its sizes."""
        bad = self._at_hint(relation)
        n_params = bad.dim(isl.dim_type.param)
        n_in = bad.dim(isl.dim_type.in_)
        wrapped = bad.wrap()
        if n_params:
            wrapped = wrapped.move_dims(
                isl.dim_type.set, 0, isl.dim_type.param, 0, n_params
            )
        point = isl_oracle.sample_point(wrapped)
        if point is None:  # pragma: no cover - the map is known to be non-empty
            return ()
        params = dict(
            zip(
                bad.get_var_names(isl.dim_type.param),
                point[:n_params],
                strict=False,
            )
        )
        source = point[n_params : n_params + n_in]
        sink = point[n_params + n_in :]
        return (self._name_instance(source), self._name_instance(sink), params)

    def _statements(self) -> dict[str, Stmt]:
        """The term's statements by id, which a refusal names its instances by."""
        return {stmt.id: stmt for stmt in self._term.stmts}

    def _named(self, *instances: tuple[str, dict[str, int]]) -> list[str]:
        """Instances as a refusal names them (:func:`loopty.ir.source.instances_text`).
        """
        return instances_text(self._statement_names(), *instances)

    def _witnessed(self, witness: Any) -> tuple[str, ...]:
        """A refusal's witness, its instances as its message names them."""
        if not isinstance(witness, tuple) or len(witness) < 2:
            return ()
        *instances, sizes = witness
        if not isinstance(sizes, Mapping) or not all(
            isinstance(instance, tuple)
            and len(instance) == 2
            and isinstance(instance[0], str)
            and isinstance(instance[1], Mapping)
            for instance in instances
        ):
            return ()
        try:
            return tuple(self._named(*instances))
        except Exception:  # noqa: BLE001 - the witness by its ids still stands
            return ()

    def _name_instance(self, point: Sequence[int]) -> tuple[str, dict[str, int]]:
        """A uniform-space point read back as ``(statement id, coordinates)``."""
        stmt_id = self._origin_layout.stmt_ids[int(point[0])]
        coords = self._origin_layout.coords[stmt_id]
        return stmt_id, {
            iname: int(value)
            for iname, value in zip(coords, point[1:], strict=False)
        }

    def _render_violation(
        self,
        text: str,
        dep: _Dep,
        witness: tuple,
        _: str,
        found: Any = None,
        step: str = "",
        *,
        violated_value: bool = True,
    ) -> str:
        """The rejection message: which instance, which cell, which way round."""
        if not witness:  # pragma: no cover - a violation always has a witness
            return f"{text} illegal: {dep.kind} on {dep.array} runs backwards"
        (source_id, source_coords), (sink_id, sink_coords), params = witness
        source_verb, sink_verb = dep.verbs()
        cell, at, note = self._cell_and_sizes(dep, source_coords, params, found)
        if dep.window is not None:
            # a window's pair, and the fix: take the window after the step,
            # which a tag that drops the order it is kept over has none of
            pair = _slot_pair_text(dep, witness, self._statements(), now=True)
            window = self._windows.get(dep.array)
            fix = (
                "a window keeps the order it was taken in, so take it after this "
                "step"
                if step not in ("tag", "on_groups", "on_items")
                else f"{self._shown_array(dep.array)} is kept in a window over the "
                "order this tag drops"
                if window is None or window.private
                else f"{self._shown_array(dep.array)} is kept in a window over the "
                "order this tag "
                "drops, one for every work item since its size is not a number "
                "(in global memory on OpenCL); a window of a number of cells is "
                "each work item's own"
            )
            if window is not None and window.scratchpad:
                fix = "work items in one group share this scratchpad slot"
            return f"{text} illegal: {pair}{at}; {fix}"
        first, second = self._named(
            (source_id, source_coords), (sink_id, sink_coords)
        )
        storage_note = ""
        if not violated_value and dep.kind in ("war", "waw"):
            from loopty.schedule.values import storage_refusal_hint

            storage_note = storage_refusal_hint(
                self, dep, violated_value=violated_value
            )
        return (
            f"{text} illegal: {first} {source_verb} {cell}, {sink_verb} by "
            f"{second}, scheduled earlier{at}{note}{storage_note}"
        )

    def _cell_and_sizes(
        self, dep: _Dep, coords: dict[str, int], params: dict[str, int], found: Any
    ) -> tuple[str, str, str]:
        """The cell a refusal names, where its pair was read off, and a note."""
        if dep.array in dict(self._term.checks):
            # the flag a checked point sets, which no line of the source names
            cell = "the check's flag"
            if found is not None:
                return cell, f" on {found.at}{found.where}", ""
            return cell, self._sizes_shown(params), ""
        if found is not None:
            return found.cell_text, f" on {found.at}{found.where}", ""
        cell = f"{dep.array}[{_cell_text(dep.source_indices, coords, params)}]"
        if any(flag == dep.array for flag, _message in self._term.checks):
            # a checked point's flag, one cell no line of the file names
            cell = self._shown_array(dep.array)
        at = self._sizes_shown(params)
        note = ""
        if _widened(dep):
            why = (
                f"no example input connects that read of {dep.through} to a "
                f"producer read and a conflicting write of {dep.array}"
                if dep.through
                else "no example input has two such instances on one cell"
            )
            note = (
                f". The pair is isl's: the cell {_subscript_text(dep, self._term)} "
                f"is read from an array, which isl cannot follow, and {why}"
            )
        return cell, at, note

    def _sizes_shown(self, params: dict[str, int]) -> str:
        """`` (at nb=1, isl's choice)``: the sizes a pair was read off at."""
        return _sizes_text(params, self._sizes, dict(self._term.reflected))

    def _at_hint(self, obj: Any) -> Any:
        """``obj`` with the sizes fixed at the hint, if it has a point there."""
        if not self._sizes:
            return obj
        names = obj.get_var_names(isl.dim_type.param)
        fixed = obj
        for name, value in self._sizes.items():
            if name in names:
                fixed = fixed.fix_val(
                    isl.dim_type.param,
                    names.index(name),
                    isl.Val.int_from_si(obj.get_ctx(), value),
                )
        return obj if fixed.is_empty() else fixed

    def _first_crossing(
        self,
        text: str,
        reindex: isl.Map,
        work: _WorkItems,
        deps: Sequence[_Dep] | None = None,
        total: isl.Map | None = None,
        *,
        exchanges: set[str] | None = None,
    ) -> tuple[str, tuple, str, _WorkItemRefusal | None] | None:
        """A dependence the schedule puts on two work items, or ``None``."""
        if deps is None:
            deps, total = self._deps, self._deps_total
        crossed = False
        spread: dict[str, isl.Map] = {}
        if total is not None:
            total = total.subtract(
                isl.Map.identity(total.get_space().domain().map_from_set())
            )
            spread = {
                axis: _apart(reindex, work.spread[axis]) for axis in work.axes
            }
            crossed = any(
                not total.intersect(spread[axis]).is_empty() for axis in work.axes
            )
        private = self._private_windows()
        # The zeros of a program's array go where the statements that store
        zeros = _zeros_ids(self._term)
        ordered = sorted(
            deps if crossed else (),
            key=lambda dep: dep.source in zeros or dep.sink in zeros,
        )
        for dep in (*ordered, *self._within):
            for axis in work.axes:
                if dep.array in private:
                    # two work items keep two windows: only a read can miss
                    # a store, made on a work item it is not on
                    if dep.window is not None or dep.kind != "raw":
                        continue
                    elsewhere = self._stored_elsewhere(dep, reindex, work, axis)
                    if elsewhere.is_empty():
                        continue
                    return self._render_crossing(
                        text, dataclasses.replace(dep, relation=elsewhere), axis,
                        reindex, work,
                    )
                apart = _apart(
                    reindex,
                    *work.placements(dep, axis),
                    source_index=self._layout.index(dep.source),
                    sink_index=self._layout.index(dep.sink),
                )
                if dep.relation.intersect(apart).is_empty():
                    continue
                # Defer only inter-statement, intra-group scratchpad
                window = self._windows.get(dep.array)
                scoped = self._term.scoped_temp(dep.array)
                is_local_scratchpad = (window is not None and window.scratchpad) or (
                    self._target in _GPU_TARGETS
                    and scoped is not None
                    and scoped.memory == "local"
                )
                if (
                    exchanges is not None
                    and is_local_scratchpad
                    and axis.startswith("l.")
                    and dep.source != dep.sink
                    and dep.source_part in ("", "sum")
                    and dep.sink_part in ("", "sum")
                ):
                    exchanges.add(dep.array)
                    continue
                return self._render_crossing(text, dep, axis, reindex, work)
        if not crossed or total is None:
            return None
        mine = _union(dep.relation for dep in deps)
        others = total if mine is None else total.subtract(mine)
        for axis in work.axes:
            crossing = others.intersect(spread[axis])
            if crossing.is_empty():
                continue
            return self._unattributed_crossing(  # pragma: no cover - see below
                text, crossing, axis, reindex, work
            )
        return None

    def _unattributed_crossing(
        self,
        text: str,
        relation: isl.Map,
        axis: str,
        reindex: isl.Map,
        work: _WorkItems,
    ) -> tuple[str, tuple, str, None]:  # pragma: no cover - loopy.flow agrees here
        """A crossing only ``loopy.flow``'s dependences have, which name no cell."""
        spread = work.spread[axis]
        witness, _, _ = self._crossing_witness(
            relation, axis, reindex, work, spread, spread
        )
        message = (
            f"{text} illegal: a dependence loopty.ir.flow finds joins two work "
            f"items of {axis}, and nothing in a kernel orders two work items "
            "through global memory"
        )
        return message, witness, f"a dependence joins two work items of {axis}", None

    def _crossing_witness(
        self,
        relation: isl.Map,
        axis: str,
        reindex: isl.Map,
        work: _WorkItems,
        source: isl.Map,
        sink: isl.Map,
    ) -> tuple[tuple, tuple[int, int], dict[str, int]]:
        """A pair of ``relation`` on two work items of ``axis``, and the two."""
        pairs = (
            reindex.apply_range(source)
            .product(reindex.apply_range(sink))
            .intersect_domain(relation.wrap())
            .intersect_range(isl.Map(_OTHER_WORK_ITEM).wrap())
        )
        full = pairs.wrap().flatten()
        points = full
        for name in work.hidden:
            names = points.get_var_names(isl.dim_type.param)
            if name in names:
                points = points.project_out(isl.dim_type.param, names.index(name), 1)
        points = self._at_hint(points)
        n_params = points.dim(isl.dim_type.param)
        names = points.get_var_names(isl.dim_type.param)
        if n_params:
            points = points.move_dims(
                isl.dim_type.set, 0, isl.dim_type.param, 0, n_params
            )
        point = isl_oracle.sample_point(points)
        if point is None:  # pragma: no cover - the pairs are known to be there
            return (), (0, 0), {}
        params = dict(zip(names, point[:n_params], strict=True))
        width = self._origin_layout.width + 1
        values = point[n_params:]
        source_instance = self._name_instance(values[:width])
        sink_instance = self._name_instance(values[width : 2 * width])
        hidden = {}
        if work.hidden:
            fixed = full
            for k, value in enumerate(values):
                fixed = fixed.fix_val(isl.dim_type.set, k, value)
            for name, value in params.items():
                k = fixed.find_dim_by_name(isl.dim_type.param, name)
                fixed = fixed.fix_val(isl.dim_type.param, k, value)
            hidden = {
                name: value
                for name, value in isl_oracle.sample_parameters(fixed).items()
                if name in work.hidden
            }
        items = values[2 * width], values[2 * width + 1]
        return (source_instance, sink_instance, params), items, hidden

    def _render_crossing(
        self, text: str, dep: _Dep, axis: str, reindex: isl.Map, work: _WorkItems
    ) -> tuple[str, tuple, str, _WorkItemRefusal]:
        """The refusal of a dependence between two work items, and its witness."""
        witness, (first, second), hidden = self._crossing_witness(
            dep.relation,
            axis,
            reindex,
            work,
            *work.placements(dep, axis),
        )
        refusal = _WorkItemRefusal(dep, witness, axis, (first, second), hidden)
        apart = dep.relation.intersect(
            _apart(
                reindex,
                *work.placements(dep, axis),
            )
        )
        real = self._real_pair(dep, apart)
        found = None
        if real is not None:
            witness, found = real
            first = second = None
        (source_id, source_coords), (sink_id, sink_coords), params = witness
        source_loop = work.loops[source_id][axis]
        sink_loop = work.loops[sink_id][axis]
        hints: list[str] = []
        if source_loop is None or sink_loop is None:
            # each access by what it does, as the pair named them: "the
            # write is in a sum", where the pair said who writes and where
            roles = {
                "raw": ("the write", "the read"),
                "war": ("the read", "the write"),
                "waw": ("the first write", "the second write"),
            }[dep.kind]
            everywhere: list[str] = []
            # the statements of those, for the zeros among them
            everywhere_ids: list[str] = []
            parts: list[str] = []
            body_a, body_b = work.body_items(dep, axis)
            for stmt_id, loop, part, role, body in (
                (source_id, source_loop, dep.source_part, roles[0], body_a),
                (sink_id, sink_loop, dep.sink_part, roles[1], body_b),
            ):
                if loop is not None:
                    continue
                if axis not in work.summed[stmt_id]:
                    if not everywhere:
                        parts.append("")
                    everywhere.append(role)
                    everywhere_ids.append(stmt_id)
                elif part == "":
                    item = work.result_items.get((stmt_id, axis))
                    where = "one work item" if item is None else f"work item {item}"
                    parts.append(
                        f"{role} is on {where} of {axis}, once its sum "
                        f"on {axis} is done"
                    )
                elif body is not None:
                    parts.append(
                        f"{role} of the shared cell runs on work item {body} of {axis}"
                    )
                elif part == "sum":
                    parts.append(f"{role} is in a sum, on every work item of {axis}")
                else:
                    parts.append(
                        f"{role} is for the length of a row, on every work item "
                        f"of {axis}"
                    )
            if everywhere:
                both = len(everywhere) > 1
                parts[parts.index("")] = (
                    f"{' and '.join(everywhere)} {'are' if both else 'is'} in no "
                    f"loop on {axis}, so on every work item of it"
                )
                # zeros the tag could not place (see _zeros_tags): why, and
                # why they are there at all (see _drop_unseen_zeros)
                zeros = _zeros_ids(self._term)
                for stmt_id in dict.fromkeys(everywhere_ids):
                    if stmt_id in zeros:
                        hints.append(self._kept_zeros_hint(zeros[stmt_id], axis))
            how = "; ".join(parts)
        else:
            one = source_loop == sink_loop
            loops = (
                self._shown(source_loop)
                if one
                else f"{self._shown(source_loop)} and {self._shown(sink_loop)}"
            )
            which = (
                f"work items {first} and {second} of it"
                if {source_loop, sink_loop} <= work.known and first is not None
                else "two work items of it"
            )
            how = (
                f"the {'loop' if one else 'loops'} {loops} on {axis} "
                f"{'runs' if one else 'run'} them on {which}"
            )
        source_verb, sink_verb = dep.verbs()
        cell, at, note = self._cell_and_sizes(dep, source_coords, params, found)
        window = self._windows.get(dep.array)
        if dep.window is None:
            first, second = self._named(
                (source_id, source_coords), (sink_id, sink_coords)
            )
            pair = f"{first} {source_verb} {cell}, {sink_verb} by {second}"
            why = (
                f"each work item keeps a window of {self._shown_array(dep.array)} "
                "of its own, which no other work item sees"
                if window is not None and window.private
                else "nothing in a kernel orders two work items through global "
                "memory"
            )
        else:
            pair = _slot_pair_text(dep, witness, self._statements())
            why = (
                f"a window of {self._shown_array(dep.array)} whose size is not a "
                "number is one for every work item (in global memory on OpenCL), "
                "so its slots are "
                "shared by them, which nothing orders; a window of a number of "
                "cells is each work item's own"
            )
        if window is not None and window.scratchpad:
            why = "scratchpad transfers between work items require synchronization"
        storage_note = ""
        if dep.window is None and dep.kind in ("war", "waw"):
            from loopty.schedule.nest import settled_nest_of
            from loopty.schedule.values import storage_refusal_hint

            val_order = settled_nest_of(self._term).value_order
            has_val = (
                val_order is not None
                and not val_order.intersect(
                    _apart(reindex, work.spread[axis])
                ).is_empty()
            )
            storage_note = storage_refusal_hint(
                self, dep, violated_value=has_val
            )
        message = (
            f"{text} illegal: {pair} on another work item{at}: {how}, and {why}"
            f"{note}{storage_note}{''.join(hints)}"
        )
        detail = (
            f"a {dep.kind} dependence on {dep.array} joins two work items of {axis}"
        )
        return message, witness, detail, refusal

    def _fact(
        self,
        kind: str,
        statement: str,
        status: str,
        witness: Any,
        detail: str,
        step: tuple[str, tuple, dict],
        oracle: str = "isl",
        reason: str = "",
        about: str = "",
        rests_on: tuple[str, ...] = (),
        term: Any = None,
        extra_provenance: Mapping[str, Any] | None = None,
    ) -> Any:
        """One ledger entry for one question about one step."""
        from lanky.ledger import Fact, Status

        is_undecided = status in ("assumed", "undecided")
        provenance: dict[str, Any] = {
            "oracle": oracle,
            "detail": detail,
            "dependences": self._flow_note,
            "target": self._target,
        }
        if witness:
            provenance["witness"] = witness
        if status == "refuted" or is_undecided:
            provenance["reason"] = reason or detail
        if extra_provenance:
            provenance.update(extra_provenance)
        suffix = f":{about}" if about else ""
        if kind in ("bijective", "monotone"):
            # decided where the sizes are as assumed (see assume)
            rests_on = (*rests_on, *self._assumption_ids)
        fact = Fact(
            # what a step means is the same on every target, and a schedule
            # retargeted shares those facts; what the target builds is not
            id=self._fact_id(
                "cast",
                (*self._steps, step),
                f"{kind}{suffix}",
                target=kind in ("buildable", "local-barriers"),
            ),
            kind=kind,
            statement=statement,
            term=term,
            status=(
                Status.REFUTED
                if status == "refuted"
                else Status.ASSUMED
                if is_undecided
                else Status.DECIDED
            ),
            decided_by=None if is_undecided else oracle,
            provenance=provenance,
            where=_called_at() or self._kernel_where(),
            owner=self._term.name,
            rests_on=rests_on,
        )
        if status == "undecided":
            from loopty.verify.decided import as_decided

            return as_decided(fact)
        return fact

    def facts(self) -> tuple:
        """Facts of the steps taken so far: term steps' rows, casts', and precision."""
        if self._is_lir_backed():
            origin = getattr(self, "_origin_schedule", None)
            return origin.facts() if origin is not None else ()
        from loopty.ir.packing import place_fact
        from loopty.schedule.schedule import _SKIP_LOOPY_BUILDABLE_CTX

        if (
            not _SKIP_LOOPY_BUILDABLE_CTX.get()
            and not self._is_lir_backed()
            and not self._is_pipeline_backed()
            and self._lowering is None
            and (self._steps or self.__dict__.get("_buildable_pending") is not None)
        ):
            try:
                self._ensure_loopy()
            except ImportError:
                pass
        self._ensure_buildable()
        steps = (
            *self.__dict__.get("_rewrites", ()),
            *self.__dict__.get("_precomputes", ()),
            *self.__dict__.get("_tabulates", ()),
            *self.__dict__.get("_implementations", ()),
        )
        rows = tuple(fact for step in steps for fact in step.facts(self))
        prec_facts = self.__dict__.get("_precision_facts", ())
        pack_facts = self.__dict__.get("_pack_facts", ())
        domains = self._term.array_types
        places = (
            place_fact(name, domains[name].domain, self._handles.name)
            for name, storage in self._layouts.items()
            if isinstance(storage, str) and storage == "packed" and name in domains
        )
        deriv_facts = self.__dict__.get("_derivation_facts", ())
        from loopty.verify.tolerance_claim import claim_facts

        return (
            *deriv_facts,
            *rows,
            *self._facts,
            *self._float32_facts(),
            *prec_facts,
            *pack_facts,
            *(fact for fact in places if fact is not None),
            *claim_facts(self),
        )

    def tolerance_report(self) -> str:
        """What the kernel claims of its rounding, and what this schedule keeps to.

        The table has the bound for the kernel as written and for this schedule,
        beside ``within=`` and ``tie_margin=`` of ``@kernel``.
        """
        from loopty.verify.tolerance_claim import tolerance_report

        return tolerance_report(self)

    def _untagged_for_readback(self) -> Any | None:
        """Return a copy of this schedule without parallel/SIMD/unroll tags."""
        if not getattr(self, "_tags", None):
            return None
        steps = getattr(self, "_steps", ())
        tag_ops = frozenset(
            {"parallel", "simd", "vectorize", "unroll", "on_groups", "on_items"}
        )
        kept_steps = [st for st in steps if st and st[0] not in tag_ops]
        if len(kept_steps) == len(steps):
            return None
        try:
            return self._rebuild(
                self._first_source,
                target=self._target,
                sizes=dict(getattr(self, "_sizes", {})),
                layouts=(
                    dict(self._layouts)
                    if getattr(self, "_layouts", None)
                    else None
                ),
                replay_steps=tuple(kept_steps),
                replay_at=tuple("" for _ in kept_steps),
            )
        except Exception:
            return None

    def check_cancellation(
        self,
        *,
        rules: str | Any = "all",
        min_severity: str = "warning",
        strict: bool = False,
        inline_temps: bool = True,
    ) -> Any:
        """Run compile-time catastrophic-cancellation lint on this schedule.

        Non-breaking by default (``strict=False``): returns a
        :class:`~loopty.verify.numeric_lint.NumericLintReport`. Pass
        ``strict=True`` to raise :class:`~loopty.verify.numeric_lint.NumericLintError`
        if any cancellation hazard is detected.
        """
        from loopty.verify.numeric_lint import lint_numerics

        return lint_numerics(
            self,
            rules=rules,
            min_severity=min_severity,  # type: ignore[arg-type]
            strict=strict,
            inline_temps=inline_temps,
        )

    def verify_numerics(
        self,
        *,
        rules: str | Any = "all",
        min_severity: str = "warning",
        strict: bool = False,
        inline_temps: bool = True,
    ) -> Any:
        """Run :meth:`check_cancellation` with a formal ``lanky.ledger.Fact``."""
        from loopty.verify.numeric_lint import verify_numerics

        return verify_numerics(
            self,
            rules=rules,
            min_severity=min_severity,  # type: ignore[arg-type]
            strict=strict,
            inline_temps=inline_temps,
        )
