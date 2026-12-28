"""Fusion, stage-fusion, beside, and loop-handle methods on Schedule."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from loopty import _lazy_module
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
)
from loopty.schedule.dependences import (
    _zeros_tags,
)
from loopty.schedule.helpers import (
    _REPLAYED_AT,
    IllegalCast,
    _called_at,
    _joined,
)
from loopty.schedule.records import (
    _Draft,
    _reindexing,
    _taken_loops,
    _transformed,
)
from loopty.schedule.transforms import (
    _affine_kernel,
    _shifts,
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
class _ScheduleFusionMixin:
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

