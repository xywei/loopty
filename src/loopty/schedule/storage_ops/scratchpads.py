"""Scratchpad aliasing, packing, explain, and storage-plan methods on Schedule."""

from __future__ import annotations

import functools
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from loopty import _lazy_module
from loopty.ir.expr import (
    SUBSCRIPT_TYPES,
    VAR_TYPES,
)
from loopty.schedule.buildable import (
    _GPU_TARGETS,
)
from loopty.schedule.helpers import (
    _REPLAYED_AT,
    _call_text,
    _called_at,
)
from loopty.schedule.space import (
    _time_map,
)
from loopty.verify.isl_reading import declining_methods

if TYPE_CHECKING:
    import islpy as isl
    import loopy as lp

    from loopty.schedule import Schedule
    from loopty.verify import oracle as isl_oracle
else:
    isl: Any = _lazy_module("islpy", globals(), "isl")
    lp: Any = _lazy_module("loopy", globals(), "lp")
    isl_oracle: Any = _lazy_module("loopty.verify.oracle", globals(), "isl_oracle")

_lower: Any = _lazy_module("loopty.backends.lower", globals(), "_lower")


@declining_methods
class _ScheduleScratchpadMixin:
    def alias_scratchpads(self, *handles: Any) -> Schedule:
        """Alias GPU ``__local``/``__shared__`` scratchpads never live together.

        Two scratchpads share cells where the last statement that touches the
        first comes before the first one that touches the second, and no loop
        around both reads in a later iteration what an earlier one stored.
        Scratchpads that are live together keep cells of their own.
        """
        from loopty.schedule.storage import UnsupportedStoragePlan

        if self._target not in _GPU_TARGETS:
            raise UnsupportedStoragePlan(
                "alias_scratchpads requires OpenCL or CUDA"
            )
        if len(handles) < 2:
            return self
        recipe = ("alias_scratchpads", tuple(handles), {})
        text = _call_text(recipe)
        if self._kernel is None:
            return self
        entry = self._kernel.default_entrypoint

        # Resolve each handle to
        # (array_name, temp_name, first_stmt_idx, last_stmt_idx, dtype).
        records_info: list[tuple[str, str, int, int, Any]] = []
        seen_arrays: set[str] = set()
        for handle in handles:
            arr = self._array(handle, text)
            if arr in seen_arrays:
                continue
            seen_arrays.add(arr)
            window = self._windows.get(arr)
            if window is None or not window.scratchpad:
                raise UnsupportedStoragePlan(
                    f"{text}: {handle!r} is not an OpenCL local scratchpad window"
                )
            temp_name = None
            for cp in reversed(self._storage_checkpoints):
                if cp.request.array == arr and cp.result.evidence is not None:
                    temp_name = cp.result.evidence.storage_name
                    break
            if temp_name is None:
                ids = self._lowering.insn_ids
                for prod in window.producers:
                    iid = ids.get(prod.id)
                    if iid in entry.id_to_insn:
                        for v in entry.id_to_insn[iid].assignee_var_names():
                            if (
                                v in entry.temporary_variables
                                and entry.temporary_variables[v].address_space
                                == lp.AddressSpace.LOCAL
                            ):
                                temp_name = v
                                break
                    if temp_name is not None:
                        break
            if temp_name is None or temp_name not in entry.temporary_variables:
                continue
            tv = entry.temporary_variables[temp_name]
            if tv.address_space != lp.AddressSpace.LOCAL:
                continue
            touches = [
                self._layout.index(stmt.id)
                for stmt in (*window.producers, *window.readers)
                if stmt.id not in self._gone
            ]
            if not touches:
                continue
            records_info.append(
                (arr, temp_name, min(touches), max(touches), tv.dtype)
            )

        def _is_inplace_boundary(
            prev_arr: str,
            prev_tname: str,
            next_arr: str,
            next_tname: str,
            stmt_idx: int,
        ) -> bool:
            """True iff ``stmt_idx`` is a single elementwise in-place handoff A -> B."""
            tv_a = entry.temporary_variables.get(prev_tname)
            tv_b = entry.temporary_variables.get(next_tname)
            if tv_a is None or tv_b is None or tv_a.shape != tv_b.shape:
                return False
            win_a = self._windows.get(prev_arr)
            win_b = self._windows.get(next_arr)
            if win_a is None or win_b is None:
                return False
            a_prods = {
                self._layout.index(s.id)
                for s in win_a.producers
                if s.id not in self._gone
            }
            b_prods = {
                self._layout.index(s.id)
                for s in win_b.producers
                if s.id not in self._gone
            }
            b_reads = {
                self._layout.index(s.id)
                for s in win_b.readers
                if s.id not in self._gone
            }
            if stmt_idx in a_prods or b_prods != {stmt_idx} or stmt_idx in b_reads:
                return False
            (b_prod_stmt,) = [s for s in win_b.producers if s.id not in self._gone]
            insn_id = self._lowering.insn_ids.get(b_prod_stmt.id)
            if insn_id not in entry.id_to_insn:
                return False
            insn = entry.id_to_insn[insn_id]
            if insn.reduction_inames():
                return False
            if not isinstance(insn.assignee, SUBSCRIPT_TYPES):
                return False
            if (
                not isinstance(insn.assignee.aggregate, VAR_TYPES)
                or insn.assignee.aggregate.name != next_tname
            ):
                return False
            from loopy.symbolic import WalkMapper

            write_idx = insn.assignee.index
            found_read = False
            mismatch = False

            class _InPlaceCheck(WalkMapper):
                def map_subscript(self, expr: Any) -> None:
                    nonlocal found_read, mismatch
                    if (
                        isinstance(expr.aggregate, VAR_TYPES)
                        and expr.aggregate.name == prev_tname
                    ):
                        if expr.index != write_idx:
                            mismatch = True
                        else:
                            found_read = True
                        return
                    super().map_subscript(expr)

                def map_variable(self, expr: Any) -> None:
                    nonlocal mismatch
                    if expr.name == prev_tname:
                        mismatch = True

            _InPlaceCheck()(insn.expression)
            return found_read and not mismatch

        # The statement order says nothing about the next iteration of a loop
        # around both scratchpads, so every pair is also checked over the time
        # the schedule runs its instances at.
        aliased: list[tuple[str, str, bool]] = list(self._aliased)

        def apart(
            members: Sequence[tuple[str, str]], arr: str, handed: str | None = None
        ) -> bool:
            """Whether no value of ``arr`` and of a member are live together.

            A value handed over in place is followed slot by slot: ``arr`` may
            overwrite the other slots of ``handed`` only once they are read.
            """
            pairs = [(member, arr, member == handed) for member, _ in members]
            if self._live_together(pairs) is not None:
                return False
            aliased.extend(pairs)
            return True

        # Greedy interval coloring: alias strictly disjoint intervals (last < first)
        # or verified in-place elementwise handoffs (last == first) of matching dtype.
        records_info.sort(key=lambda item: (item[2], item[3], item[0]))
        groups: list[tuple[Any, int, bool, list[tuple[str, str]]]] = []
        for arr, tname, first, last, dtype in records_info:
            placed = False
            for idx_g, (g_dtype, g_last, g_inplace, members) in enumerate(groups):
                if g_dtype != dtype:
                    continue
                if g_last < first and apart(members, arr):
                    members.append((arr, tname))
                    groups[idx_g] = (g_dtype, last, g_inplace, members)
                    placed = True
                    break
                if (
                    g_last == first
                    and _is_inplace_boundary(
                        members[-1][0], members[-1][1], arr, tname, first
                    )
                    and apart(members, arr, handed=members[-1][0])
                ):
                    members.append((arr, tname))
                    groups[idx_g] = (g_dtype, last, True, members)
                    placed = True
                    break
            if not placed:
                groups.append((dtype, last, False, [(arr, tname)]))

        alias_groups = [
            (members, inplace) for _, _, inplace, members in groups if len(members) >= 2
        ]
        if not alias_groups:
            return self

        draft = self._draft()
        assert draft.kernel is not None
        from pytools import UniqueNameGenerator

        cur_entry = draft.kernel.default_entrypoint
        vng = UniqueNameGenerator(
            cur_entry.all_variable_names()
            | {
                tv.base_storage
                for tv in cur_entry.temporary_variables.values()
                if tv.base_storage is not None
            }
        )
        new_tvs = dict(cur_entry.temporary_variables)
        for members, inplace in alias_groups:
            base_name = vng(f"{members[0][0]}_shared")
            for _, tname in members:
                tv = new_tvs[tname]
                new_tvs[tname] = tv.copy(
                    base_storage=base_name,
                    _base_storage_access_may_be_aliasing=inplace,
                )
        draft.kernel = draft.kernel.with_kernel(
            cur_entry.copy(temporary_variables=new_tvs)
        )
        staged = self._clone()
        staged._aliased = tuple(aliased)
        alloc_fn = getattr(lp, "allocate_temporaries_for_base_storage", None)
        if alloc_fn is None:
            import loopy.transform.data as lp_data

            alloc_fn = getattr(lp_data, "allocate_temporaries_for_base_storage", None)
        if alloc_fn is not None:
            from loopty.verify.isl_reading import declining

            with declining():
                inferred = lp.infer_unknown_types(
                    draft.kernel, expect_completion=False
                )
            draft.kernel = alloc_fn(inferred)
        return staged._commit_storage(draft, text, recipe, [])


    def _check_aliased(self, text: str) -> None:
        """Refuse ``text`` where it lets two scratchpads that share cells collide."""
        found = self._live_together(self._aliased)
        if found is None:
            return
        from loopty.schedule.storage import UnsupportedStoragePlan

        kept, other = map(self._shown_array, found)
        raise UnsupportedStoragePlan(
            f"{text}: alias_scratchpads gave {kept} and {other} the same cells, and "
            f"in this order {other} is stored before the last read of {kept}. Take "
            "alias_scratchpads after this step, which then sees the order it makes"
        )


    def _live_together(
        self, pairs: Sequence[tuple[str, str, bool]]
    ) -> tuple[str, str] | None:
        """The first scratchpad of ``pairs`` that loses a value, and to which one."""
        if not pairs:
            return None
        from loopty.verify import window as win

        unordered = frozenset().union(*self._outside.values())
        time = _time_map(self._layout, self._order, self._tags, unordered)
        schedule = self._reindex.apply_range(time).intersect_domain(self._origin)
        before = win.earlier(schedule, self._origin)
        lifetimes = functools.cache(self._scratchpad_lifetimes)
        for first, second, slots in pairs:
            for kept, other in ((first, second), (second, first)):
                if self._overwrites(
                    lifetimes(kept), lifetimes(other), before, slots=slots
                ):
                    return kept, other
        return None


    def _scratchpad_lifetimes(
        self, array: str
    ) -> tuple[isl.Map, isl.Map, isl.Map]:
        """What stores ``array``, ``{ writer -> cell }``, for whom, and in which slot.

        The second map takes a reader to the writers whose values it reads, the
        third a cell to its slot in the window.
        """
        from loopty.ir.flow import schedule_of
        from loopty.verify import window as win

        window = self._windows[array]
        layout = self._origin_layout
        writes = self._stores(window.producers, array)
        source = None
        if window.versioned:
            source, instances = win._aligned(schedule_of(self._term), self._origin)
            source = source.intersect_domain(instances)
        stored = isl.Map.empty(writes.apply_range(writes.reverse()).get_space())
        # A statement that accumulates into the window reads it as well.
        statements = {s.id: s for s in (*window.producers, *window.readers)}
        for access in win.accesses(self._term, array, tuple(statements.values())):
            if access.kind != "read":
                continue
            read = win.uniform_access(
                access.stmt, layout.index(access.stmt.id), layout.width,
                access.inames, access.domain, access.indices,
            )
            if source is None:
                read, stores = win._aligned(read, writes)
                last = read.apply_range(stores.reverse())
            else:
                last = win.last_writers(read, writes, source)
            stored, last = win._aligned(stored, last)
            stored = stored.union(last)
        return writes, stored, window.placement.isl_map()


    @staticmethod
    def _overwrites(kept: tuple, other: tuple, before: isl.Map, *, slots: bool) -> bool:
        """Whether ``other`` is stored between a store of ``kept`` and its read.

        With ``slots``, only a store into the slot that ``kept`` is read from.
        """
        from loopty.verify import window as win

        writes, stored, placement = kept
        others, _, other_placement = other
        writes, stored, others, before = win._aligned(writes, stored, others, before)
        # w -> [r -> w'], where r reads what w stored and w' runs between them
        between = before.intersect_range(others.domain())
        if slots:
            slot, writes_ = win._aligned(placement, writes)
            other_slot, others_ = win._aligned(other_placement, others)
            shared = writes_.apply_range(slot).apply_range(
                others_.apply_range(other_slot).reverse()
            )
            between, shared = win._aligned(between, shared)
            between = between.intersect(shared)
        stored, between, later = win._aligned(stored, between, before.reverse())
        triples = stored.reverse().range_product(between).intersect_range(later.wrap())
        return not triples.is_empty()


    def pack(self, *handles: Any) -> Schedule:
        """Store arrays over a polyhedral domain packed, a row at a time."""
        text = f"pack({', '.join(repr(handle) for handle in handles)})"
        if not handles:
            raise ValueError("pack() names the arrays to store packed")
        arrays = [self._array(handle, text) for handle in handles]
        if self._lowering is None:
            self._ensure_loopy()
        for handle, name in zip(handles, arrays, strict=True):
            if name not in self._lowering.storage:
                raise ValueError(
                    f"{text}: {handle!r} is not an array over a Where, Sigma or "
                    f"union domain of {self._handles.name}, and a dense or "
                    "ragged array is stored one way"
                )
        layouts = {**self._layouts, **dict.fromkeys(arrays, "packed")}
        out = self._rebuild(
            self._first_source,
            target=self._target,
            sizes=dict(self._sizes),
            layouts=layouts,
            replay_steps=self._steps,
            replay_at=self._steps_at,
            preserve_made_at=True,
        )
        out = out._derive(
            examples=None if self._examples is None else dict(self._examples),
        )
        out._steps = (*out._steps, ("pack", tuple(handles), {}))
        out._steps_at = (*out._steps_at, _called_at())
        out._history = (*out._history, text)
        return out


    def explain(
        self,
        *,
        point: Mapping[str, int] | None = None,
        sizes: Mapping[str, int] | None = None,
        of: Any = None,
    ) -> Any:
        """Trace a statement point or summarize this schedule's checked transforms."""
        if getattr(self, "_lir_schedule", None) is not None:
            return self._lir_schedule.explain()
        if point is None:
            preset_report = self.__dict__.get("_preset_report")
            lines = [
                f"Schedule({self._term.name!r}, target={self._target!r})",
                f"Order: {tuple(self._order)}",
                f"Tags: {dict(self._tags)}",
                "History:",
            ]
            if self._history:
                lines.extend(f"  - {step}" for step in self._history)
            else:
                lines.append("  (identity schedule)")
            if preset_report is not None:
                lines.append("")
                lines.append(preset_report.explain())
            return "\n".join(lines)

        from loopty.schedule.explain import explain

        return explain(self, point=point, sizes=sizes, of=of)


    def storage(self, value: Any) -> Any:
        """Build an experimental scoped storage plan without changing this schedule."""
        from loopty.schedule.storage import StoragePlan

        return StoragePlan(self, value)


    def materialize(self, *plans: Any) -> Schedule:
        """Validate and apply one or more storage plans bound to this snapshot."""
        from loopty.schedule.storage import StoragePlan, UnsupportedStoragePlan

        if not plans:
            raise TypeError(
                "materialize takes at least one plan built by schedule.storage(value)"
            )
        for plan in plans:
            if not isinstance(plan, StoragePlan):
                raise TypeError(
                    "materialize takes a plan built by schedule.storage(value)"
                )
            if plan._schedule is not self:
                raise ValueError(
                    "storage plan belongs to a different schedule snapshot; rebuild it"
                )
            reason = plan._limit()
            if reason is not None:
                raise UnsupportedStoragePlan(reason)
        token = _REPLAYED_AT.set(_called_at())
        try:
            current = self
            for plan in plans:
                current = plan._apply_unchecked(current)
            return current
        finally:
            _REPLAYED_AT.reset(token)

