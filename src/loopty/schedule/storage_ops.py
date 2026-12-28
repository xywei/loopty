"""Fusion, beside, pack, substitute, contract, and storage methods on Schedule."""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import pymbolic.primitives as prim
from lanky.ledger import fact_id
from pymbolic.mapper.substitutor import substitute

from loopty import _lazy_module
from loopty.ir import idx
from loopty.ir.handles import (
    Array,
    Call,
    Kept,
    Loop,
)
from loopty.schedule.buildable import (
    _C_TARGETS,
    _GPU_TARGETS,
    _replicate_row_lengths,
    _sum_priorities,
)
from loopty.schedule.dependences import (
    _accesses,
    _CarriedRead,
    _Dep,
    _grid_axis,
    _same_cell,
    _scoped_indices,
    _union,
    _zeros_tags,
)
from loopty.schedule.helpers import (
    _REPLAYED_AT,
    IllegalCast,
    _call_text,
    _called_at,
    _cell_names,
    _cell_text,
    _computed_in,
    _joined,
    _not_pointwise,
    _replaying,
    _slot_index,
    parallel_tag,
)
from loopty.schedule.private_axes import (
    _collapse_private_hw_axes as _collapse_private_hw_axes,
)
from loopty.schedule.private_axes import (
    _linear_terms as _linear_terms,
)
from loopty.schedule.private_axes import (
    _shrink_private_local_axes as _shrink_private_local_axes,
)
from loopty.schedule.private_axes import (
    shrink_private_axes as shrink_private_axes,
)
from loopty.schedule.records import (
    Defined,
    Step,
    Window,
    _Definedness,
    _Draft,
    _reindexing,
    _taken_loops,
    _transformed,
    _with_priority,
)
from loopty.schedule.space import (
    _codegen_nests,
    _embed,
    _time_map,
)
from loopty.schedule.transforms import (
    _affine_kernel,
    _prepare_opencl_local,
    _shifts,
    _stepped,
    _substituted_kernel,
)
from loopty.schedule.transforms import (
    _common_strides as _common_strides,
)
from loopty.schedule.transforms import (
    _counted as _counted,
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
from loopty.ir.expr import (
    SUBSCRIPT_TYPES,
    VAR_TYPES,
)

_lower: Any = _lazy_module("loopty.backends.lower", globals(), "_lower")


@declining_methods
class _ScheduleStorageMixin:
    def fuse(
        self, *loops: Any, shift: int | Sequence[int] = 0, **spelled: Any
    ) -> Schedule:
        """Run the calls of the named loops in one loop nest, along those loops."""
        if getattr(self, "_lir_schedule", None) is not None:
            if len(loops) != 2:
                raise TypeError(
                    "fuse() on an LIR-backed schedule expects two region/loop handles"
                )
            return self._wrap_lir_schedule(
                self._lir_schedule.fuse(
                    loops[0], loops[1], name=spelled.get("name")
                )
            )
        if spelled or any(isinstance(item, str | Call) for item in loops):
            raise TypeError(self._fuse_spelled(loops, spelled))
        return self._fuse(loops, shift, hint=True)

    def fuse_stages(
        self,
        loops: Sequence[Any] | str | Any,
        second: Any = None,
        *,
        shared: Sequence[Any] = (),
        memory: str = "auto",
        group_axis: int | None = 0,
        local_size: int | bool | None = None,
        alias_shared: bool = False,
        name: str | None = None,
    ) -> Schedule:
        """Fuse sequential stages over a shared outer loop and contract intermedia..."""
        from loopty.ir.region_lineage import (
            AFFINE_STATUS,
            RegionHandle,
            RegionLineage,
            RegionLineageEdge,
        )
        from loopty.schedule.storage import UnsupportedStoragePlan

        if getattr(self, "_pipeline", None) is not None:
            new_pipe = self._pipeline.fuse_stages(loops, second, name=name)
            return self._wrap_internal_pipeline(new_pipe)

        if getattr(self, "_lir_schedule", None) is not None:
            if second is not None:
                nxt = self._lir_schedule.fuse_stages(loops, second, name=name)
            else:
                nxt = self._lir_schedule.fuse_stages(loops, name=name)
            return self._wrap_lir_schedule(nxt)

        # Normalize stage/region-handle arguments (e.g. fuse_stages("k1", "k2")).
        raw_items: tuple[Any, ...]
        if second is not None:
            raw_items = (loops, second)
        elif isinstance(loops, (str, RegionHandle)):
            raise ValueError(
                "fuse_stages() requires at least two stage loops or region handles"
            )
        else:
            raw_items = tuple(loops)

        stage_parent_ids: list[str] = []
        resolved_loops: list[Any] = []
        for item in raw_items:
            if isinstance(item, (str, RegionHandle)):
                rh = self.region(item)
                if not rh.loops:
                    raise ValueError(
                        f"fuse_stages(): region {rh.id!r} has no loop to fuse"
                    )
                stage_parent_ids.append(rh.id)
                resolved_loops.append(self._handle_of(rh.loops[0]))
            else:
                resolved_loops.append(item)
        stage_loops = tuple(resolved_loops)
        if len(stage_loops) < 2:
            raise ValueError(
                "fuse_stages() requires a sequence of at least two stage loops"
            )
        if isinstance(shared, Array | Kept):
            shared_handles: tuple[Any, ...] = (shared,)
        else:
            shared_handles = tuple(shared)
        if memory not in ("auto", "local", "private"):
            raise ValueError(
                "fuse_stages() memory must be 'auto', 'local', or 'private'"
            )
        resolved_memory = (
            ("local" if self._target in _GPU_TARGETS else "private")
            if memory == "auto"
            else memory
        )
        if resolved_memory == "local" and self._target not in _GPU_TARGETS:
            raise UnsupportedStoragePlan(
                "work-group local storage requires OpenCL or CUDA"
            )
        if group_axis is not None:
            if isinstance(group_axis, bool) or not isinstance(group_axis, int):
                raise TypeError("group_axis must be a non-negative integer or None")
            if group_axis < 0:
                raise ValueError("group_axis must be non-negative")
            if self._target == "c" and group_axis != 0:
                raise ValueError(
                    "C target supports only group_axis=0 (OpenMP parallel) or None"
                )
        skip_local = local_size is False or local_size == 0
        if not skip_local and local_size is not None:
            if isinstance(local_size, bool) or not isinstance(local_size, int):
                raise TypeError(
                    "local_size must be a positive integer, None, or False"
                )
            if local_size < 1:
                raise ValueError("local_size must be positive")
            if self._target not in _GPU_TARGETS:
                raise UnsupportedStoragePlan("local_size requires OpenCL or CUDA")
        if not isinstance(alias_shared, bool):
            raise TypeError("alias_shared must be a bool")

        token = _REPLAYED_AT.set(_called_at())
        try:
            sched = self.fuse(*stage_loops)
            for arr_handle in shared_handles:
                sched = sched.contract(arr_handle, memory=resolved_memory)
            if group_axis is not None:
                if self._target in _GPU_TARGETS:
                    sched = sched.on_groups(stage_loops[0], axis=group_axis)
                else:
                    sched = sched.parallel(stage_loops[0])

            if self._target in _GPU_TARGETS and not skip_local and (
                local_size is not None or resolved_memory == "local"
            ):
                fused_iname = sched._loop(stage_loops[0], "fuse_stages")
                live_stmts = [
                    sid
                    for sid in sched._layout.stmt_ids
                    if sid not in sched._gone
                    and fused_iname in sched._layout.coords[sid]
                ]
                inner_names: list[str] = []
                all_have_inner = bool(live_stmts)
                for sid in live_stmts:
                    coords = [
                        loop
                        for loop in sched._order
                        if loop in sched._layout.coords[sid]
                    ]
                    pos = coords.index(fused_iname)
                    inner = [
                        loop
                        for loop in coords[pos + 1 :]
                        if loop not in sched._tags
                    ]
                    if not inner:
                        all_have_inner = False
                        continue
                    if inner[-1] not in inner_names:
                        inner_names.append(inner[-1])

                if local_size is not None:
                    if not all_have_inner or not inner_names:
                        raise ValueError(
                            "fuse_stages(..., local_size=...) requires an untagged "
                            "inner spatial loop in every fused stage"
                        )
                    handles = [sched._handle_of(name) for name in inner_names]
                    for h in handles:
                        sched = sched.split(h, local_size)
                    sched = sched.on_items(*(h.inner for h in handles), axis=0)
                elif (
                    all_have_inner
                    and inner_names
                    and sched._kernel is not None
                ):
                    from loopy.diagnostic import StaticValueFindingError

                    entry = sched._kernel.default_entrypoint
                    all_const = True
                    for name in inner_names:
                        try:
                            length = entry.get_constant_iname_length(name)
                            if not isinstance(length, int) or length < 1:
                                all_const = False
                                break
                        except StaticValueFindingError:
                            all_const = False
                            break
                    if all_const:
                        handles = [sched._handle_of(name) for name in inner_names]
                        sched = sched.on_items(*handles, axis=0)

            if (
                alias_shared
                and self._target in _GPU_TARGETS
                and resolved_memory == "local"
                and len(shared_handles) >= 2
            ):
                sched = sched.alias_scratchpads(*shared_handles)
            if len(stage_parent_ids) >= 2:
                fused_id = name if name is not None else "+".join(stage_parent_ids)
                prev_lin = self.region_lineage()
                edge = RegionLineageEdge(
                    transform="fuse",
                    parents=tuple(stage_parent_ids),
                    children=(fused_id,),
                    child_statuses=((fused_id, AFFINE_STATUS),),
                    details=f"fused stages {stage_parent_ids} into {fused_id!r}",
                )
                sched._region_lineage = RegionLineage(
                    edges=(*prev_lin.edges, edge),
                    active=sched.regions(),
                )
            return sched
        finally:
            _REPLAYED_AT.reset(token)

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

    def _fuse_spelled(self, items: Sequence[Any], spelled: Mapping[str, Any]) -> str:
        """Why 0.3's ``fuse("unpack", "reconstruct", loops=1)`` is refused."""
        unknown = [name for name in spelled if name != "loops"]
        if unknown:
            return f"fuse() got an unexpected keyword argument {unknown[0]!r}"
        depth = spelled.get("loops")
        nests = [self._nest_of(item) for item in items]
        written = ""
        if items and all(nests):
            count = depth if isinstance(depth, int) else min(len(n) for n in nests)
            if 1 <= count <= min(len(nest) for nest in nests):
                handles = [repr(self._handle_of(nest[count - 1])) for nest in nests]
                written = f"fuse({', '.join(handles)})"
        bad = next((item for item in items if isinstance(item, str | Call)), None)
        if bad is None:
            head = (
                "fuse() takes no loops=: it fuses each call's loops down to the loop "
                "named of it"
            )
        else:
            given = (
                f"the string {bad!r}" if isinstance(bad, str) else f"the call {bad!r}"
            )
            head = (
                "fuse() takes a loop handle of each call, the loop it fuses down to, "
                f"not {given}"
            )
        if written:
            return f"{head}: write {written}"
        example = self._an_example("loop")
        return f"{head}, such as {example}" if example else head

    def _nest_of(self, item: Any) -> list[str]:
        """The loops around every statement of a call or of a loop, outermost first."""
        stmts: list[str] = []
        if isinstance(item, Loop):
            try:
                stmts = self._fused_side(self._loop(item, "fuse()"))
            except (TypeError, ValueError):
                return []
        else:
            labels: tuple[str, ...] | None = None
            if isinstance(item, Call) and item.root is self._handles.root:
                labels = item._labels
            elif isinstance(item, str):
                index = self._handles
                sites = [
                    site
                    for site in index.sites
                    if site[-1] == item
                    or (
                        index.sites[site].kernel == item
                        and len(index.calls.get(site[:-1], {}).get(item, ())) == 1
                    )
                ]
                labels = sites[0] if len(sites) == 1 else None
            if labels is None:
                return []
            calls = {(scope.call,): scope.statements for scope in self._term.scopes}
            for call in self._term.calls:
                calls.setdefault((*call.within, call.label), call.statements)
            stmts = [
                stmt_id
                for stmt_id in calls.get(labels, ())
                if stmt_id not in self._gone
            ]
        nests = [
            [loop for loop in self._order if loop in self._layout.coords[stmt_id]]
            for stmt_id in stmts
        ]
        common: list[str] = []
        for loops in zip(*nests, strict=False):
            if any(loop != loops[0] for loop in loops):
                break
            common.append(loops[0])
        return common if nests else []

    def _fuse(
        self,
        handles: Sequence[Any],
        shift: int | Sequence[int],
        hint: bool,
    ) -> Schedule:
        """:meth:`fuse`, with ``hint`` saying whether a refusal names a fix."""
        given = shift if isinstance(shift, int) else tuple(shift)
        options = [f"shift={given!r}"] if given else []
        text = f"fuse({', '.join([*(repr(h) for h in handles), *options])})"
        kwargs: dict[str, Any] = {"shift": given} if given else {}
        recipe = ("fuse", tuple(handles), kwargs)
        if len(handles) < 2:
            raise ValueError(
                f"{text}: a fusion names a loop of each of two calls or more, the "
                "loop each is fused down to"
            )
        named = [self._loop(handle, text) for handle in handles]
        for handle, name in zip(handles, named, strict=True):
            if name not in self._order:
                raise ValueError(
                    f"{text}: {handle!r} is a loop of a sum, which runs inside one "
                    "instance of its statement; a fusion fuses loops of statements"
                )
        sides = [self._fused_side(name) for name in named]
        nests = [
            self._fused_nest(side, name, handle, text)
            for side, name, handle in zip(sides, named, handles, strict=True)
        ]
        depths = [len(nest) for nest in nests]
        if len(set(depths)) > 1:
            listed = _joined(
                f"{handle!r} at depth {depth}"
                for handle, depth in zip(handles, depths, strict=True)
            )
            raise ValueError(
                f"{text}: a fusion fuses each call's loops down to the loop named, "
                f"at one depth in every call, and the loops named are {listed}"
            )
        depth = depths[0]
        prefix_len = 0
        while prefix_len < depth and len({nest[prefix_len] for nest in nests}) == 1:
            prefix_len += 1
        if prefix_len == depth:
            raise ValueError(
                f"{text}: {handles[0]!r} and {handles[1]!r} run in one "
                f"loop already, {self._shown(nests[0][0])}"
            )
        suffixes = [nest[prefix_len:] for nest in nests]
        suffix_depth = depth - prefix_len
        for k in range(1, len(handles)):
            for j in range(k):
                common = sorted(set(sides[j]) & set(sides[k]))
                shared = [name for name in suffixes[j] if name in suffixes[k]]
                if common or shared:
                    loop = shared[0] if shared else named[k]
                    raise ValueError(
                        f"{text}: {handles[j]!r} and {handles[k]!r} run in one "
                        f"loop already, {self._shown(loop)}"
                    )
        position = self._layout.index
        for k in range(1, len(handles)):
            if max(position(s) for s in sides[k - 1]) > min(
                position(s) for s in sides[k]
            ):
                raise ValueError(
                    f"{text}: {handles[k]!r} runs before {handles[k - 1]!r} in "
                    f"{self._handles.name}; name the loops in the order their "
                    "calls run"
                )
        shifts = _shifts(given, suffix_depth, text)
        first = suffixes[0]
        identity = _reindexing(
            first, first, [f"b{k} = a{k}" for k in range(suffix_depth)]
        )
        maps = [identity]
        for k, suffix in enumerate(suffixes[1:], start=1):
            maps.append(
                _reindexing(
                    suffix,
                    first,
                    [f"b{j} = a{j} + ({k * shifts[j]})" for j in range(suffix_depth)],
                )
            )
        pieces: dict[str, isl.Map] = {}
        for stmt_id, coords in self._layout.coords.items():
            if stmt_id in self._gone:
                continue
            for suffix, piece in zip(suffixes, maps, strict=True):
                if set(coords) & set(suffix):
                    pieces[stmt_id] = piece
                    break
        renamed = {
            suffix[j]: first[j]
            for suffix in suffixes[1:]
            for j in range(suffix_depth)
        }
        try:
            return self._moved(identity, pieces, text, recipe, renamed=renamed)
        except IllegalCast as exc:
            if not hint or exc.fact is None or exc.fact.kind != "monotone":
                raise
            accepted = self._accepted_fusions(sides, suffixes, shifts)
            checked = self._fused_check(handles, exc.witness)
            if not accepted and checked is None:
                raise
            fixes = []
            if accepted:
                fixes.append(
                    f"{accepted[0]} runs every dependence between them "
                    + (
                        "forward"
                        if len(accepted) == 1
                        else f"forward, and so does {accepted[1]}"
                    )
                )
            if checked is not None:
                fixes.append(checked)
            message = f"{exc.summary}; " + "; ".join(fixes)
            provenance = {**exc.fact.provenance, "reason": message}
            fact = dataclasses.replace(exc.fact, provenance=provenance)
            raise IllegalCast(
                message,
                witness=exc.witness,
                fact=fact,
                instances=exc.instances,
                fix="; ".join(fixes),
            ) from None

    def _fused_check(self, handles: Sequence[Any], witness: Any) -> str | None:
        """The fusion of a checked point that a refused fusion ran past, or ``None``."""
        if (
            not witness
            or not isinstance(witness, tuple)
            or len(witness) != 3
            or not isinstance(witness[0], tuple)
            or len(witness[0]) != 2
            or not isinstance(witness[0][0], str)
        ):
            return None
        (source_id, _coords), _sink, _sizes = witness
        found = self._handles.check_stmts.get(source_id)
        if found is None:
            return None
        inames = self._term.stmt(source_id).inames
        loops = [
            binder for binder in self._handles.check_binders if binder.name in inames
        ]
        for producer in handles:
            try:
                name = self._loop(producer, "fuse()")
                depth = len(
                    self._fused_nest(self._fused_side(name), name, producer, "fuse()")
                )
            except (TypeError, ValueError):
                continue
            if depth > len(loops):
                continue
            check = Loop(self._handles, loops[depth - 1])
            try:
                self._fuse([producer, check], 0, hint=False)
            except (IllegalCast, ValueError):
                continue
            return (
                f"fuse({producer!r}, {check!r}) runs the check in {producer!r}, "
                "each cell as it is written"
            )
        return None

    def _accepted_fusions(
        self,
        sides: Sequence[Sequence[str]],
        nests: Sequence[Sequence[str]],
        shifts: tuple[int, ...],
    ) -> list[str]:
        """The fusions of a refused one that the checker accepts, as written."""
        depth = len(nests[0])
        out: list[str] = []

        def handles_at(count: int) -> list[Loop]:
            return [self._handle_of(nest[count - 1]) for nest in nests]

        def accepted(shift: tuple[int, ...], count: int) -> bool:
            value: int | tuple[int, ...] = shift[0] if len(shift) == 1 else shift
            try:
                self._fuse(handles_at(count), value, hint=False)
            except (IllegalCast, ValueError):
                return False
            return True

        def written(shift: tuple[int, ...], count: int) -> str:
            options = [repr(handle) for handle in handles_at(count)]
            if any(shift):
                value = shift[0] if len(shift) == 1 else shift
                options.append(f"shift={value!r}")
            return f"fuse({', '.join(options)})"

        def least(count: int) -> tuple[int, ...] | None:
            found = [0] * count
            for k in range(1, len(nests)):
                pair = self._least_shift(
                    sides[k - 1], sides[k], nests[k - 1][:count], nests[k][:count]
                )
                if pair is None:
                    return None
                found = [max(a, b) for a, b in zip(found, pair, strict=True)]
            return tuple(found)

        smallest = least(depth)
        if smallest is not None and smallest != shifts and accepted(smallest, depth):
            out.append(written(smallest, depth))
        for count in range(depth - 1, 0, -1):
            candidates = [(0,) * count]
            fewer = least(count)
            if fewer is not None and any(fewer):
                candidates.append(fewer)
            found = next(
                (shift for shift in candidates if accepted(shift, count)), None
            )
            if found is not None:
                out.append(written(found, count))
                break
        return out

    def loop_names(self) -> tuple[str, ...]:
        """Return the names of all active loops in this schedule, outermost first.

        Includes loops introduced by transforms such as :meth:`expand_reduction`,
        :meth:`split`, :meth:`tile`, :meth:`batch`, and :meth:`affine`, as well
        as any remaining inline reduction binders.
        """
        seen: list[str] = list(self._order)
        known = set(seen)
        for name in self._reductions:
            if name not in known:
                seen.append(name)
                known.add(name)
        return tuple(seen)

    def loop(self, name: str) -> Loop:
        """Return a :class:`~loopty.ir.handles.Loop` handle for ``name``.

        Provides public, handle-safe lookup for loops created dynamically by
        transforms such as :meth:`expand_reduction`, :meth:`split`,
        :meth:`tile`, or :meth:`batch` without reaching into private internals.
        Raises :class:`ValueError` listing available loop names when ``name``
        is not an active loop of this schedule.
        """
        if not isinstance(name, str):
            raise TypeError(f"loop() expects a loop name (str), got {name!r}")
        available = self.loop_names()
        if name not in available:
            shown = ", ".join(available) if available else "(none)"
            raise ValueError(
                f"unknown loop {name!r} in {self!r}; available loops: {shown}"
            )
        try:
            return self._handle_of(name)
        except ValueError as exc:
            shown = ", ".join(available) if available else "(none)"
            raise ValueError(
                f"unknown loop {name!r} in {self!r}; available loops: {shown}"
            ) from exc

    def _handle_of(self, name: str) -> Loop:
        """The handle a loop of the kernel is printed by (see :meth:`_shown`)."""
        best = None
        for key, names in self._loops.items():
            if not isinstance(names, tuple) or name not in names:
                continue
            binder, made, part = key
            own = (made if binder is None else binder.name) == name and not part
            if best is None or (own and not best[0]):
                best = (own, key)
        if best is None:
            raise ValueError(f"{name} is no loop of the source of {self!r}")
        binder, made, part = best[1]
        return Loop(self._handles, binder, part, made)

    def beside(self, *loops: Any, share: Sequence[int] | None = None) -> Schedule:
        """Run independent calls at once, on separate work groups of one launch."""
        given = tuple(share) if share is not None else (1,) * len(loops)
        options = [f"share={given!r}"] if share is not None else []
        text = f"beside({', '.join([*(repr(h) for h in loops), *options])})"
        recipe = ("beside", tuple(loops), {"share": given} if share is not None else {})
        if len(loops) < 2:
            raise ValueError(
                f"{text}: beside places the loops of two calls or more, the "
                "outermost loop of each"
            )
        if len(given) != len(loops):
            raise ValueError(
                f"{text}: share gives one number per loop, {len(loops)} here, "
                f"not {len(given)}"
            )
        for number in given:
            if isinstance(number, bool) or not isinstance(number, int) or number < 1:
                raise ValueError(
                    f"{text}: a share is a positive number of groups, not {number!r}"
                )
        if self._target in _C_TARGETS:
            raise ValueError(
                f"{text}: the C target runs no work groups; write the schedule for "
                "a device target, Schedule(..., target='opencl')"
            )
        named = [self._loop(handle, text) for handle in loops]
        for handle, name in zip(loops, named, strict=True):
            if name not in self._order:
                raise ValueError(
                    f"{text}: {handle!r} is a loop of a sum, which runs inside one "
                    "instance of its statement; beside places loops of statements"
                )
        if len(set(named)) < len(named):
            raise ValueError(f"{text}: a loop is named twice")
        tagged = [handle for handle, name in zip(loops, named, strict=True)
                  if name in self._tags]
        if tagged:
            raise ValueError(
                f"{text}: {tagged[0]!r} carries a tag already; beside puts the "
                "loops on the work groups itself, so place the loops beside each "
                "other before tagging them"
            )
        sides = [self._fused_side(name) for name in named]
        for side, name, handle in zip(sides, named, loops, strict=True):
            nest = self._fused_nest(side, name, handle, text)
            if len(nest) != 1:
                raise ValueError(
                    f"{text}: {handle!r} runs inside {self._shown(nest[0])}; beside "
                    "places the outermost loop of each call, its loop over pieces "
                    "of work"
                )
        for k in range(1, len(sides)):
            for j in range(k):
                if set(sides[j]) & set(sides[k]):
                    raise ValueError(
                        f"{text}: {loops[j]!r} and {loops[k]!r} run in one loop "
                        "already"
                    )
        independent = self._beside_independent(sides, loops, text, recipe)

        draft = self._draft()
        taken = (
            set(draft.order)
            | set(draft.reductions)
            | set(self._params)
            | set(self._term.sizes)
            | {name for name, _ in self._term.params}
        )
        if self._lowering is None:
            self._ensure_loopy()
        entry = self._lowering.kernel.default_entrypoint
        taken |= set(entry.all_variable_names())

        def fresh(base: str) -> str:
            name = base
            while name in taken:
                name += "_"
            taken.add(name)
            return name

        block, slot = fresh("block"), fresh("slot")
        rounds = sum(given)
        maps = []
        offset = 0
        for name, number in zip(named, given, strict=True):
            maps.append(
                _reindexing(
                    (name,),
                    (block, slot),
                    [
                        f"a0 = {number} * b0 + b1 - {offset}",
                        f"{offset} <= b1 < {offset + number}",
                    ],
                )
            )
            offset += number
        pieces: dict[str, isl.Map] = {}
        for side, piece in zip(sides, maps, strict=True):
            for stmt_id in side:
                pieces[stmt_id] = piece
        slots = []
        offset = 0
        for handle, number in zip(loops, given, strict=True):
            slots.append(f"{handle!r} at slots {offset} to {offset + number - 1}")
            offset += number
        placement = self._fact(
            "placement",
            f"each work group after {text} runs pieces of one call only, chosen "
            "by its group index: in every round of "
            f"{rounds} consecutive groups, " + _joined(slots, "and"),
            status="decided",
            witness=None,
            detail="the calls' slots are disjoint ranges of a round by "
            "construction, and each call's map onto its slots is one for one "
            "(the bijective fact of this step)",
            step=recipe,
        )

        mapping = maps[0]
        self._reindex_into(draft, mapping, text, pieces)
        inputs = _taken_loops(pieces.values(), draft.order)
        draft.made.extend([block, slot])
        positions = sorted(draft.order.index(name) for name in inputs)
        kept = [name for name in draft.order if name not in inputs]
        first = positions[0]
        draft.order = [*kept[:first], block, slot, *kept[first:]]
        self._affine_into(draft, mapping, pieces)
        draft.kernel = self._ordered_by_dependences(draft)
        placed = {slot: "g.0", block: "g.1"}
        draft.tags.update(placed)
        zeros = _zeros_tags(draft, self._term, self._lowering.insn_ids)
        draft.tags.update(zeros)
        draft.kernel = _transformed(draft.kernel, lp.tag_inames, {**placed, **zeros})
        draft.kernel = _transformed(
            draft.kernel, _replicate_row_lengths, self._lowering.row_length_inits
        )
        return self._commit(draft, text, recipe, leading=(independent, placement))

    def _beside_independent(
        self,
        sides: Sequence[Sequence[str]],
        loops: Sequence[Any],
        text: str,
        recipe: tuple[str, tuple, dict],
    ) -> Any:
        """The ``independent`` fact of :meth:`beside`, or its refusal."""
        part = {stmt_id: k for k, side in enumerate(sides) for stmt_id in side}
        checked = 0
        for dep in (*self._deps, *self._updates):
            first, second = part.get(dep.source), part.get(dep.sink)
            if first is None or second is None:
                continue
            checked += 1
            if first == second:
                continue
            witness = self._pair_in(dep.relation)
            source_verb, sink_verb = dep.verbs()
            cell = self._shown_array(dep.array)
            if witness:
                (_source, source_coords), _sink, params = witness
                cell, _at, _note = self._cell_and_sizes(
                    dep, source_coords, params, None
                )
            message = (
                f"{text} illegal: {loops[first]!r} {source_verb} "
                f"{cell}, which {loops[second]!r} "
                f"{'reads' if sink_verb == 'read' else 'writes'}; calls placed "
                "beside each other run in no order, so they may not touch a cell "
                "another of them writes"
            )
            if witness:
                (s_id, s_at), (t_id, t_at), _params = witness
                message += f" (for example {s_id} at {s_at} and {t_id} at {t_at})"
            fact = self._fact(
                "independent",
                f"the calls placed by {text} touch no cell another of them writes",
                status="refuted",
                witness=witness,
                detail=f"a {dep.kind} dependence on {dep.array} joins two of them",
                step=recipe,
                reason=message,
            )
            raise IllegalCast(
                message,
                witness=witness,
                fact=fact,
                instances=self._witnessed(witness),
            )
        return self._fact(
            "independent",
            f"the calls placed by {text} touch no cell another of them writes",
            status="decided",
            witness=None,
            detail=f"no dependence of the program joins two of them ({checked} "
            "dependences of theirs checked)",
            step=recipe,
        )

    def _fused_side(self, name: str) -> list[str]:
        """The statements that run in a loop, in term order, which :meth:`fuse` mo..."""
        return [
            stmt_id
            for stmt_id in self._layout.stmt_ids
            if stmt_id not in self._gone and name in self._layout.coords[stmt_id]
        ]

    def _fused_nest(
        self, stmts: Sequence[str], name: str, handle: Any, text: str
    ) -> tuple[str, ...]:
        """The loops from the outermost down to ``name``, around every statement."""
        nests = [
            [loop for loop in self._order if loop in self._layout.coords[stmt_id]]
            for stmt_id in stmts
        ]
        if not nests:
            raise ValueError(f"{text}: no statement runs in {handle!r}")
        prefixes = {tuple(nest[: nest.index(name) + 1]) for nest in nests}
        if len(prefixes) > 1:
            raise ValueError(
                f"{text}: the statements in {handle!r} run in different loops "
                "around it, and a fusion moves the loops around them"
            )
        return next(iter(prefixes))

    def _least_shift(
        self,
        first: Sequence[str],
        second: Sequence[str],
        mine: Sequence[str],
        theirs: Sequence[str],
    ) -> tuple[int, ...] | None:
        """The least shift per loop that runs the dependences of two sides forward."""
        layout = self._layout
        width = layout.width + 1
        source = ", ".join(f"a{k}" for k in range(width))
        target = ", ".join(f"b{k}" for k in range(width))
        least: list[int] = []
        for mine_loop, their_loop in zip(mine, theirs, strict=True):
            best: int | None = None
            for dep in self._deps:
                if dep.source not in first or dep.sink not in second:
                    continue
                relation = dep.relation.apply_domain(self._reindex).apply_range(
                    self._reindex
                )
                a = layout.coords[dep.source].index(mine_loop) + 1
                b = layout.coords[dep.sink].index(their_loop) + 1
                distance = isl.Map(
                    f"{{ [{source}, {target}] -> [d] : d = a{a} - b{b} }}"
                ).align_params(relation.get_space())
                values = relation.wrap().flatten().apply(distance)
                if values.is_empty():
                    continue
                for _piece, value in values.dim_max(0).get_pieces():
                    if not value.is_cst():
                        return None
                    found = value.get_constant_val().to_python()
                    best = found if best is None else max(best, found)
            least.append(0 if best is None else int(best))
        return tuple(least)

    def _statements_named(self, pieces: Mapping[str, isl.Map]) -> dict[str, isl.Map]:
        """The maps per statement of :meth:`affine`, by statement id."""
        if self._lowering is not None:
            spelled = {
                insn: stmt_id for stmt_id, insn in self._lowering.insn_ids.items()
            }
        else:
            import re

            spelled = {
                re.sub(r"[^A-Za-z0-9_]", "_", stmt.id): stmt.id
                for stmt in self._term.stmts
            }
        ids = {stmt.id for stmt in self._term.stmts}
        # isl reads no id that differs from its spelling, so no two names
        # given here are one statement's.
        return {
            name if name in ids else spelled.get(name, name): piece
            for name, piece in pieces.items()
        }

    def _spelling_hint(self, mapping: Any) -> str | None:
        """What to write for a statement whose id isl cannot read, if one is."""
        if not isinstance(mapping, str):
            return None
        named = [
            stmt.id
            for stmt in self._term.stmts
            if _lower._sanitize(stmt.id) != stmt.id and f"{stmt.id}[" in mapping
        ]
        if not named:
            return None
        spellings = ", ".join(
            f"{stmt_id} as {_lower._sanitize(stmt_id)}" for stmt_id in named
        )
        return (
            "A statement whose id isl cannot read as a tuple name is named with "
            "every character other than a letter, a digit or an underscore "
            f"spelled _: {spellings}"
        )

    def _affine_into(
        self,
        draft: _Draft,
        mapping: isl.Map,
        pieces: Mapping[str, isl.Map] | None = None,
    ) -> None:
        """Rewrite the draft's kernel along ``mapping``, or record why not."""
        if draft.kernel is None:
            return
        if pieces is not None:
            ids = self._lowering.insn_ids
            pieces = {ids[stmt_id]: piece for stmt_id, piece in pieces.items()}
        kernel, reason = _affine_kernel(
            draft.kernel, mapping, pieces, self._term.sizes
        )
        if reason is None:
            draft.kernel = kernel
        else:
            draft.kernel = None
            draft.unbuildable = reason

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
        out = type(self)(
            self._first_source,
            target=self._target,
            sizes=self._sizes,
            _layouts=layouts,
        )
        out._made_at = self._made_at
        out = _replaying(out, self._steps, self._steps_at)
        out = out._clone()
        out._steps = (*out._steps, ("pack", tuple(handles), {}))
        out._steps_at = (*out._steps_at, _called_at())
        out._history = (*out._history, text)
        out._examples = None if self._examples is None else dict(self._examples)
        return out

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
            from loopty.backends.backend import WindowRequest, lower_window
            from loopty.verify.storage_evidence import StorageCheckpoint
            from loopty.verify.storage_input import InputEvidence

            ids = self._lowering.insn_ids
            request = WindowRequest(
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
            result = lower_window(request)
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
