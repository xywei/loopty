"""Verify cooperative work-group exchanges in Loopy's linearized launch order.

The hardware barriers of a Hopper kernel (``mbarrier``) are checked in
:mod:`loopty.verify.mbarrier`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import islpy as isl
import loopy as lp
from loopy.diagnostic import LoopyError, StaticValueFindingError
from loopy.kernel.data import LocalInameTag
from loopy.schedule import (
    Barrier,
    CallKernel,
    EnterLoop,
    LeaveLoop,
    ReturnFromKernel,
    RunInstruction,
)

from loopty.verify.execution_evidence import _linearized
from loopty.verify.named import as_isl, as_isl_set
from loopty.verify.storage_evidence import UnsupportedStoragePlan

if TYPE_CHECKING:
    from loopty.schedule import Schedule


def _require(ok: bool, reason: str) -> None:
    if not ok:
        raise UnsupportedStoragePlan(f"scratchpad exchange requires {reason}")


def _is_local_fence(item: Any) -> bool:
    return (
        isinstance(item, Barrier)
        and item.synchronization_kind == "local"
        and item.mem_kind == "local"
        and item.originating_insn_id is None
    )


@dataclass(frozen=True)
class _AccessSite:
    pos: int
    stack: tuple[tuple[int, str], ...]
    insn_id: str
    temp_name: str


@dataclass(frozen=True)
class BarrierWitness:
    """Verified barrier separation witness for one scratchpad storage group."""

    array: str
    temp_name: str
    writers: tuple[str, ...]
    readers: tuple[str, ...]
    intra_barriers: tuple[tuple[str, str, int], ...]
    reuse_barriers: tuple[tuple[str, str, str, int], ...]


@dataclass(frozen=True)
class _CheckedExchange:
    unit: Any
    order: tuple[Any, ...]
    arrays: tuple[str, ...] = ()
    witnesses: tuple[BarrierWitness, ...] = ()
    barrier_positions: tuple[int, ...] = ()

    def order_matches(self) -> bool:
        # Loopy can expose a mutable list. Keep the unit unchanged for its
        # code generation cache and compare against the order we verified.
        return self.order == tuple(self.unit.default_entrypoint.linearization or ())


CheckedExchange = _CheckedExchange


def _parse_linearization(
    items: Sequence[Any],
) -> tuple[
    dict[str, list[tuple[int, tuple[tuple[int, str], ...]]]],
    list[tuple[int, Barrier, tuple[tuple[int, str], ...]]],
]:
    """Validate single-launch structure and balanced loop nesting."""
    seq = list(items)
    _require(
        len(seq) >= 2
        and isinstance(seq[0], CallKernel)
        and isinstance(seq[-1], ReturnFromKernel),
        "one launch",
    )
    stack: list[tuple[int, str]] = []
    insn_positions: dict[str, list[tuple[int, tuple[tuple[int, str], ...]]]] = {}
    barriers: list[tuple[int, Barrier, tuple[tuple[int, str], ...]]] = []
    for pos in range(1, len(seq) - 1):
        item = seq[pos]
        _require(
            not isinstance(item, CallKernel | ReturnFromKernel),
            "one launch",
        )
        if isinstance(item, EnterLoop):
            stack.append((pos, item.iname))
        elif isinstance(item, LeaveLoop):
            _require(
                bool(stack) and stack[-1][1] == item.iname,
                "balanced sequential loop nesting",
            )
            stack.pop()
        elif isinstance(item, RunInstruction):
            insn_positions.setdefault(item.insn_id, []).append((pos, tuple(stack)))
        elif isinstance(item, Barrier):
            barriers.append((pos, item, tuple(stack)))
    _require(not stack, "balanced sequential loop nesting")
    return insn_positions, barriers


def _common_prefix(
    a: tuple[tuple[int, str], ...], b: tuple[tuple[int, str], ...]
) -> tuple[tuple[int, str], ...]:
    n = min(len(a), len(b))
    k = 0
    while k < n and a[k] == b[k]:
        k += 1
    return a[:k]


def _find_intra_barrier(
    u: _AccessSite,
    v: _AccessSite,
    lca: tuple[tuple[int, str], ...],
    fences: Sequence[tuple[int, tuple[tuple[int, str], ...]]],
) -> int | None:
    """Return a fence position separating ``u`` before ``v`` within ``lca``."""
    lca_len = len(lca)
    for b_pos, b_stack in fences:
        if not (u.pos < b_pos < v.pos):
            continue
        if b_stack == lca:
            return b_pos
        b_len = len(b_stack)
        if b_len > lca_len and (
            b_stack == u.stack[:b_len] or b_stack == v.stack[:b_len]
        ):
            return b_pos
    return None


def _find_reuse_barrier(
    u: _AccessSite,
    v: _AccessSite,
    prefix: tuple[tuple[int, str], ...],
    fences: Sequence[tuple[int, tuple[tuple[int, str], ...]]],
) -> int | None:
    """Return a fence position separating ``v`` (iter k) from ``u`` (iter k+1)."""
    p_len = len(prefix)
    for b_pos, b_stack in fences:
        b_len = len(b_stack)
        if b_len < p_len or b_stack[:p_len] != prefix:
            continue
        if b_pos > v.pos and b_stack == v.stack[:b_len]:
            return b_pos
        if b_pos < u.pos and b_stack == u.stack[:b_len]:
            return b_pos
    return None


def _verify_pair_barriers(
    label: str,
    temp_name: str,
    writers: Sequence[_AccessSite],
    readers: Sequence[_AccessSite],
    fences: Sequence[tuple[int, tuple[tuple[int, str], ...]]],
    *,
    check_waw: bool = False,
    cross_temp_only: bool = False,
    required_pairs: set[tuple[str, str]] | None = None,
) -> BarrierWitness:
    """Verify intra-iteration and loop-reuse barriers for one storage group."""
    _require(bool(writers) and bool(readers), f"writers and readers for {label}")
    pairs: list[tuple[_AccessSite, _AccessSite]] = []
    for w in writers:
        for r in readers:
            if w.pos == r.pos:
                continue
            if cross_temp_only and w.temp_name == r.temp_name:
                continue
            first, second = (w, r) if w.pos < r.pos else (r, w)
            if (
                required_pairs is not None
                and (first.insn_id, second.insn_id) not in required_pairs
            ):
                continue
            pairs.append((first, second))
    for idx_a, w1 in enumerate(writers):
        for w2 in writers[idx_a + 1 :]:
            if w1.pos == w2.pos:
                continue
            first, second = (w1, w2) if w1.pos < w2.pos else (w2, w1)
            if (
                required_pairs is not None
                and (first.insn_id, second.insn_id) not in required_pairs
            ):
                continue
            if cross_temp_only:
                if w1.temp_name != w2.temp_name:
                    pairs.append((first, second))
            elif check_waw or w1.temp_name != w2.temp_name:
                pairs.append((first, second))

    intra_witnesses: list[tuple[str, str, int]] = []
    reuse_witnesses: list[tuple[str, str, str, int]] = []
    for u, v in pairs:
        lca = _common_prefix(u.stack, v.stack)
        b_intra = _find_intra_barrier(u, v, lca, fences)
        _require(
            b_intra is not None,
            f"a local memory fence between {u.insn_id} and {v.insn_id} for {label}",
        )
        assert b_intra is not None
        intra_witnesses.append((u.insn_id, v.insn_id, b_intra))
        for depth in range(len(lca)):
            prefix = lca[: depth + 1]
            loop_name = lca[depth][1]
            b_reuse = _find_reuse_barrier(u, v, prefix, fences)
            _require(
                b_reuse is not None,
                f"a local memory fence before reuse of {label} across loop {loop_name}",
            )
            assert b_reuse is not None
            reuse_witnesses.append((loop_name, v.insn_id, u.insn_id, b_reuse))

    return BarrierWitness(
        array=label,
        temp_name=temp_name,
        writers=tuple(dict.fromkeys(w.insn_id for w in writers)),
        readers=tuple(dict.fromkeys(r.insn_id for r in readers)),
        intra_barriers=tuple(intra_witnesses),
        reuse_barriers=tuple(reuse_witnesses),
    )


def _verify_order(items, loops, writer, reader):
    """Verify two-phase launch order with explicit serial loop nest ``loops``."""
    insn_positions, raw_barriers = _parse_linearization(items)
    expected_loops = tuple(loops)
    w_sites = insn_positions.get(writer, [])
    r_sites = insn_positions.get(reader, [])
    _require(
        len(w_sites) == 1
        and len(r_sites) == 1
        and tuple(name for _, name in w_sites[0][1]) == expected_loops
        and tuple(name for _, name in r_sites[0][1]) == expected_loops
        and w_sites[0][0] < r_sites[0][0],
        "the checked serial loop order",
    )
    fences = [
        (pos, stack) for pos, item, stack in raw_barriers if _is_local_fence(item)
    ]
    w_site = _AccessSite(w_sites[0][0], w_sites[0][1], writer, "buf")
    r_site = _AccessSite(r_sites[0][0], r_sites[0][1], reader, "buf")
    _verify_pair_barriers("scratchpad", "buf", [w_site], [r_site], fences)


def _loop_bounds_uniform(
    entry: Any, loop_name: str, local_inames: set[str]
) -> bool:
    """True iff ``loop_name`` bounds do not depend on any local work-item axis."""
    bnds = entry.get_iname_bounds(loop_name)
    for pw in (
        as_isl(bnds.lower_bound_pw_aff), as_isl(bnds.upper_bound_pw_aff),
        as_isl(bnds.size),
    ):
        for dt in (isl.dim_type.in_, isl.dim_type.param):
            for i in range(pw.dim(dt)):
                name = pw.get_dim_name(dt, i)
                if name in local_inames and pw.involves_dims(dt, i, 1):
                    return False
    return True


def _domain_has_full_local_axis(
    dom: isl.Set, loc_name: str, full_width: int
) -> bool:
    """True iff ``loc_name`` takes every value ``0..full_width-1`` in ``dom``."""
    dim = isl.dim_type.set
    idx = dom.find_dim_by_name(dim, loc_name)
    if idx < 0:
        return True
    contexts = dom.project_out(dim, idx, 1)
    if contexts.is_empty():
        return True
    whole = (
        contexts.insert_dims(dim, idx, 1)
        .set_dim_name(dim, idx, loc_name)
        .lower_bound_val(dim, idx, 0)
        .upper_bound_val(dim, idx, full_width - 1)
    )
    return bool(dom.is_equal(whole))


def _resolve_temp_name(schedule: Schedule, entry: Any, array: str) -> str:
    """Resolve logical scratchpad ``array`` to its Loopy ``LOCAL`` temporary."""
    if array not in schedule.windows:
        tv = entry.temporary_variables.get(array)
        _require(
            tv is not None and tv.address_space == lp.AddressSpace.LOCAL,
            f"a single local temporary implementing {array}",
        )
        return array
    window = schedule.windows[array]
    ids = schedule.lowering.insn_ids
    candidates: set[str] = set()
    for producer in window.producers:
        insn_id = ids.get(producer.id)
        if insn_id in entry.id_to_insn:
            candidates.update(entry.id_to_insn[insn_id].assignee_var_names())
    # Also cross-check against any retained storage checkpoint for this array.
    for cp in reversed(schedule._storage_checkpoints):
        if cp.request.array == array and cp.result.evidence is not None:
            candidates.add(cp.result.evidence.storage_name)
            break
    local_temps = [
        name
        for name in sorted(candidates)
        if name in entry.temporary_variables
        and entry.temporary_variables[name].address_space == lp.AddressSpace.LOCAL
    ]
    _require(
        len(local_temps) == 1,
        f"a single local temporary implementing {array}",
    )
    return local_temps[0]


def _has_cross_statement_waw(schedule: Schedule, array: str) -> bool:
    return any(
        dep.array == array and dep.kind == "waw" and dep.source != dep.sink
        for dep in schedule._deps
    )


def _bind_exchange(
    schedule: Schedule, arrays: str | Sequence[str]
) -> _CheckedExchange:
    array_names = (
        (arrays,) if isinstance(arrays, str) else tuple(dict.fromkeys(arrays))
    )
    local_temps = tuple(getattr(schedule, "_parallel_reduce_temps", ()))
    return verify_local_barriers(
        schedule, arrays=array_names, local_temps=local_temps
    )


def _cross_item_insn_pairs(schedule: Schedule, array: str) -> set[tuple[str, str]]:
    """Return Loopy instruction-ID pairs with cross-work-item deps on ``array``."""
    from loopty.schedule.schedule import _apart, _work_items

    ids = schedule.lowering.insn_ids
    sums: dict[str, list[str]] = {}
    for name, key in schedule._reductions.items():
        sums.setdefault(key.rsplit(":", 1)[0], []).append(name)
    work = _work_items(
        schedule._layout,
        schedule._tags,
        schedule._code,
        set(schedule._params) | set(schedule._term.sizes),
        sums,
        ids,
        schedule._parallel_reduce_axes,
    )
    if work is None:
        return set()
    reindex = schedule._reindex
    pairs: set[tuple[str, str]] = set()
    for dep in schedule._deps:
        if dep.array != array or dep.source == dep.sink:
            continue
        for axis in work.axes:
            if not axis.startswith("l."):
                continue
            apart = _apart(
                reindex,
                *work.placements(dep, axis),
                source_index=schedule._layout.index(dep.source),
                sink_index=schedule._layout.index(dep.sink),
            )
            if not dep.relation.intersect(apart).is_empty():
                u_id = ids.get(dep.source)
                v_id = ids.get(dep.sink)
                if u_id is not None and v_id is not None:
                    pairs.add((u_id, v_id))
                    pairs.add((v_id, u_id))
    return pairs


def verify_local_barriers(
    schedule: Schedule,
    arrays: Sequence[str] = (),
    local_temps: Sequence[str] = (),
) -> _CheckedExchange:
    """Verify uniform barriers and race-free ``__local`` reuse for a schedule."""
    from loopty.schedule.hoist import hoist_invariants
    from loopty.verify.isl_bridge import static_max_of_pw_aff

    array_names = tuple(dict.fromkeys(arrays))
    temp_names_req = tuple(dict.fromkeys(local_temps))
    _require(
        bool(array_names) or bool(temp_names_req),
        "at least one scratchpad array or local reduction buffer",
    )
    _require(
        schedule.target in ("opencl", "cuda") and schedule._code is not None,
        "an OpenCL or CUDA kernel with generated code",
    )
    _require(
        schedule.buildable[0],
        f"a buildable GPU kernel ({schedule.buildable[1]})",
    )
    for array in array_names:
        window = schedule.windows.get(array)
        scoped = schedule.term.scoped_temp(array)
        _require(
            (window is not None and window.scratchpad)
            or (scoped is not None and scoped.memory == "local"),
            f"a local scratchpad window for {array}",
        )

    try:
        # Always start from this step's code, never the parent's checked unit.
        unit = _linearized(hoist_invariants(schedule._code))
        entry = unit.default_entrypoint
        order = tuple(entry.linearization or ())
        insn_positions, raw_barriers = _parse_linearization(order)

        # Every instruction in the kernel must appear in the checked order.
        _require(
            set(insn_positions) == set(entry.id_to_insn),
            "every kernel instruction in the linearized schedule",
        )

        # Collect local work-group axes and verify constant positive work-group sizes.
        local_iname_axis: dict[str, int] = {}
        wg_size: dict[int, int] = {}
        for iname in entry.all_inames():
            ltags = entry.iname_tags_of_type(iname, LocalInameTag)
            if not ltags:
                continue
            _require(len(ltags) == 1, f"a single local axis tag on {iname}")
            (ltag,) = ltags
            axis = ltag.axis
            try:
                width = entry.get_constant_iname_length(iname)
            except StaticValueFindingError as exc:
                try:
                    max_aff = static_max_of_pw_aff(
                        entry.get_iname_bounds(iname).size, constants_only=True
                    )
                    max_val = max_aff.get_constant_val()
                    if not max_val.is_int():
                        raise StaticValueFindingError("non-integer bound") from exc
                    width = int(max_val.to_python())
                except StaticValueFindingError:
                    raise UnsupportedStoragePlan(
                        "scratchpad exchange requires constant local axis "
                        f"length for {iname}"
                    ) from exc
            _require(
                isinstance(width, int) and width >= 1,
                f"positive constant local axis length for {iname}",
            )
            local_iname_axis[iname] = axis
            wg_size[axis] = max(wg_size.get(axis, 0), width)
        _require(bool(wg_size), "at least one local work-item axis")

        local_inames = set(local_iname_axis)
        assumptions = as_isl_set(entry.assumptions)

        # Verify every local barrier is uniform (zero barrier divergence).
        uniform_fences: list[tuple[int, tuple[tuple[int, str], ...]]] = []
        for pos, item, b_stack in raw_barriers:
            if not _is_local_fence(item):
                continue
            for _enter_pos, loop_name in b_stack:
                _require(
                    loop_name not in local_inames,
                    f"local barrier outside local loop {loop_name}",
                )
                _require(
                    _loop_bounds_uniform(entry, loop_name, local_inames),
                    f"uniform loop bounds for {loop_name} around local barrier",
                )
                dom = as_isl_set(entry.get_inames_domain(loop_name))
                dom, assumed = isl.align_two(dom, assumptions)
                dom = dom.intersect_params(assumed)
                for loc_name in dom.get_var_names(isl.dim_type.set):
                    if loc_name in local_iname_axis:
                        axis = local_iname_axis[loc_name]
                        _require(
                            _domain_has_full_local_axis(dom, loc_name, wg_size[axis]),
                            f"all work items active around barrier inside {loop_name}",
                        )
            uniform_fences.append((pos, b_stack))

        # Resolve each exchanged scratchpad array to its LOCAL temporary.
        array_to_temp: dict[str, str] = {}
        for array in array_names:
            temp_name = _resolve_temp_name(schedule, entry, array)
            array_to_temp[array] = temp_name

        for temp_name in temp_names_req:
            tv = entry.temporary_variables.get(temp_name)
            _require(
                tv is not None and tv.address_space == lp.AddressSpace.LOCAL,
                f"a local reduction buffer temporary {temp_name}",
            )

        # Group ALL local temporaries in the kernel by physical base_storage so
        # aliased scratchpads (alias_shared=True) are always barrier-verified too.
        storage_groups: dict[str, list[str]] = {}
        for tname, tv in entry.temporary_variables.items():
            if tv.address_space == lp.AddressSpace.LOCAL:
                base = tv.base_storage or tname
                storage_groups.setdefault(base, []).append(tname)

        # Verify barrier separation per exchanged scratchpad array, per internal
        # local reduction buffer, AND per physical base_storage group.
        witnesses: list[BarrierWitness] = []
        used_barriers: set[int] = set()

        def collect_sites(
            temp_names: set[str],
        ) -> tuple[list[_AccessSite], list[_AccessSite]]:
            writes: list[_AccessSite] = []
            reads: list[_AccessSite] = []
            for insn_id, sites in insn_positions.items():
                insn = entry.id_to_insn[insn_id]
                w_temps = temp_names & set(insn.assignee_var_names())
                r_temps = temp_names & set(insn.read_dependency_names())
                if not w_temps and not r_temps:
                    continue
                # Verify every instruction touching a local buffer covers all axes.
                insn_axes = {
                    local_iname_axis[i]
                    for i in (set(insn.within_inames) | set(insn.reduction_inames()))
                    if i in local_iname_axis
                }
                _require(
                    insn_axes == set(wg_size),
                    f"instruction {insn_id} to cover every local work-group axis",
                )
                for pos, stack in sites:
                    for tname in sorted(w_temps):
                        writes.append(_AccessSite(pos, stack, insn_id, tname))
                    for tname in sorted(r_temps):
                        reads.append(_AccessSite(pos, stack, insn_id, tname))
            writes.sort(key=lambda s: s.pos)
            reads.sort(key=lambda s: s.pos)
            return writes, reads

        for array in array_names:
            temp_name = array_to_temp[array]
            writes, reads = collect_sites({temp_name})
            req_pairs = (
                None
                if array in schedule.windows
                else _cross_item_insn_pairs(schedule, array)
            )
            witness = _verify_pair_barriers(
                array,
                temp_name,
                writes,
                reads,
                uniform_fences,
                check_waw=_has_cross_statement_waw(schedule, array),
                required_pairs=req_pairs,
            )
            witnesses.append(witness)
            used_barriers.update(pos for _, _, pos in witness.intra_barriers)
            used_barriers.update(pos for _, _, _, pos in witness.reuse_barriers)

        checked_temps = set(array_to_temp.values())
        for temp_name in temp_names_req:
            if temp_name in checked_temps:
                continue
            writes, reads = collect_sites({temp_name})
            witness = _verify_pair_barriers(
                temp_name,
                temp_name,
                writes,
                reads,
                uniform_fences,
                check_waw=True,
            )
            witnesses.append(witness)
            used_barriers.update(pos for _, _, pos in witness.intra_barriers)
            used_barriers.update(pos for _, _, _, pos in witness.reuse_barriers)

        # If multiple local temporaries alias the same physical base_storage,
        # verify barrier separation between accesses to distinct logical buffers.
        for base, member_list in sorted(storage_groups.items()):
            if len(member_list) <= 1:
                continue
            member_temps = set(member_list)
            label = "+".join(sorted(member_list))
            writes, reads = collect_sites(member_temps)
            witness = _verify_pair_barriers(
                label,
                base,
                writes,
                reads,
                uniform_fences,
                check_waw=True,
                cross_temp_only=True,
            )
            witnesses.append(witness)
            used_barriers.update(pos for _, _, pos in witness.intra_barriers)
            used_barriers.update(pos for _, _, _, pos in witness.reuse_barriers)

        return _CheckedExchange(
            unit=unit,
            order=order,
            arrays=array_names,
            witnesses=tuple(witnesses),
            barrier_positions=tuple(sorted(used_barriers)),
        )
    except LoopyError as exc:
        raise UnsupportedStoragePlan(
            f"cannot schedule scratchpad exchange: {exc}"
        ) from exc
