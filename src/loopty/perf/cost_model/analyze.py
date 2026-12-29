"""Core ``loopy.TranslationUnit`` static cost, occupancy, and spill analysis."""

from __future__ import annotations

import math
from collections.abc import (
    Iterable,
    Mapping,
)
from typing import Any

from loopty.backends.protocol import get_target_caps
from loopty.perf.roofline import _eval_symbolic_int as _eval_int_expr
from loopty.perf.roofline import _expr_vars_generic as _expr_vars

from .metrics import (
    _analyze_barriers,
    _analyze_wasm_subkernels,
    _classify_global_subscript,
    _collect_reduction_nodes,
    _collect_subscripts,
    _count_expr_flops,
    _dtype_is_inexact,
    _dtype_itemsize,
    _eval_shape_elems,
    _extract_iname_extents,
    _tile_registers,
)
from .profiles import (
    CostModelReport,
    DeviceProfile,
    PerfDiagnostic,
    resolve_device_profile,
)


def _iter_subkernels(t_unit: Any) -> list[Any]:
    seen: set[int] = set()
    out: list[Any] = []
    callables = list(getattr(t_unit, "callables_table", {}).values())
    if (
        not callables
        and (entry := getattr(t_unit, "default_entrypoint", None)) is not None
    ):
        callables = [entry]
    for item in callables:
        sub = getattr(item, "subkernel", item)
        if hasattr(sub, "instructions") and id(sub) not in seen:
            seen.add(id(sub))
            out.append(sub)
    return out


def _resolve_wg_size(
    t_unit: Any,
    sub: Any,
    *,
    target: str,
    device: DeviceProfile,
    hints: Mapping[str, int],
    iname_extents: Mapping[str, int],
) -> int | None:
    from loopy.kernel.data import LocalInameTag

    local_by_axis: dict[int, list[str]] = {}
    for name, iname in sub.inames.items():
        for tag in iname.tags:
            if isinstance(tag, LocalInameTag):
                local_by_axis.setdefault(tag.axis, []).append(name)
    if not local_by_axis:
        return 1 if (device.kind == "gpu" and get_target_caps(target).is_gpu) else None

    try:
        _g, local_dims = sub.get_grid_size_upper_bounds_as_exprs(t_unit.callables_table)
    except Exception:  # noqa: BLE001
        local_dims = ()
    if local_dims:
        vals = [_eval_int_expr(d, hints) for d in local_dims]
        if all(v is not None and v > 0 for v in vals):
            return math.prod(v for v in vals if v is not None)

    total = 1
    for _axis, names in sorted(local_by_axis.items()):
        exts = [iname_extents.get(n) for n in names]
        if any(e is None for e in exts):
            return None
        axis_ext = max(e for e in exts if e is not None)
        if axis_ext <= 0:
            return None
        total *= axis_ext
    return total


def analyze_tunit(
    t_unit: Any,
    *,
    kernel_name: str | None = None,
    target: str = "opencl",
    device: DeviceProfile | str | Any | None = None,
    shape_hints: Mapping[str, int] | None = None,
    barrier_count_override: int | None = None,
    exactness: str | None = None,
    max_memory_mb: float | None = None,
) -> CostModelReport:
    """Statically analyze a Loopy ``TranslationUnit`` into a CostModelReport."""
    import loopy as lp
    from loopy.kernel.data import (
        GroupInameTag,
        IlpBaseTag,
        LocalInameTag,
        UnrollTag,
        VectorizeTag,
    )

    profile = resolve_device_profile(device, target=target)
    hints = {str(k): int(v) for k, v in (shape_hints or {}).items()}
    subs = _iter_subkernels(t_unit)
    entry = getattr(t_unit, "default_entrypoint", subs[0] if subs else None)
    resolved_name = kernel_name or getattr(entry, "name", "kernel")

    if not subs:
        return CostModelReport(
            kernel_name=resolved_name,
            target=target,
            device=profile,
            wg_size=None,
            local_mem_bytes=0,
            private_mem_bytes=0,
            estimated_registers_per_item=0,
            estimated_wgs_per_sm=None,
            estimated_occupancy_pct=None,
            barrier_count=0,
            coalesced_global_reads=0,
            strided_global_reads=0,
            coalesced_global_writes=0,
            strided_global_writes=0,
            estimated_flops_per_wg=None,
            estimated_global_bytes_per_wg=None,
            arithmetic_intensity=None,
            score=0.0,
            warnings=(),
        )

    local_mem_bytes = private_mem_bytes = est_regs = barrier_count = (
        barriers_in_loop
    ) = 0
    coal_reads = strided_reads = coal_writes = strided_writes = 0
    any_sym_wg = False
    wg_sizes: list[int] = []
    max_barrier_trip: int | None = None
    strided_details: list[str] = []
    flops_total: float | None = 0.0
    bytes_total: float | None = 0.0

    for sub in subs:
        iname_extents = _extract_iname_extents(sub, hints)
        sub_wg = _resolve_wg_size(
            t_unit,
            sub,
            target=target,
            device=profile,
            hints=hints,
            iname_extents=iname_extents,
        )
        if sub_wg is not None:
            wg_sizes.append(sub_wg)
        elif profile.kind == "gpu" and get_target_caps(target).is_gpu:
            any_sym_wg = True

        sub_regs = 8
        global_arrays: dict[str, Any] = {}
        arg_dtypes: dict[str, Any] = {}
        for arg in sub.args:
            arg_dtypes[arg.name] = getattr(arg, "dtype", None)
            if isinstance(arg, lp.ArrayArg):
                sub_regs += 2
                if arg.address_space == lp.AddressSpace.GLOBAL:
                    global_arrays[arg.name] = arg
            else:
                sub_regs += max(
                    1,
                    math.ceil((_dtype_itemsize(getattr(arg, "dtype", None)) or 4) / 4),
                )

        for tv_name, tv in sub.temporary_variables.items():
            arg_dtypes[tv_name] = getattr(tv, "dtype", None)
            addr = getattr(tv, "address_space", None)
            if addr == lp.AddressSpace.GLOBAL:
                global_arrays[tv_name] = tv
            n_elems = _eval_shape_elems(getattr(tv, "shape", ()), hints, lp.auto)
            itemsize = _dtype_itemsize(getattr(tv, "dtype", None))
            if n_elems is None or itemsize is None:
                continue
            nbytes = n_elems * itemsize
            regs_per_elem = max(1, math.ceil(itemsize / 4))
            if addr == lp.AddressSpace.LOCAL:
                local_mem_bytes += nbytes
            elif addr == lp.AddressSpace.PRIVATE:
                private_mem_bytes += nbytes
                sub_regs += n_elems * regs_per_elem
            elif addr is lp.auto:
                sub_regs += min(n_elems, 32) * regs_per_elem

        unr_ilp_inames: dict[str, int] = {}
        seq_inames: set[str] = set()
        l0_inames: set[str] = set()
        g_inames: set[str] = set()
        for name, iname in sub.inames.items():
            tags = iname.tags
            if any(isinstance(t, LocalInameTag) and t.axis == 0 for t in tags):
                l0_inames.add(name)
            if any(isinstance(t, GroupInameTag) for t in tags):
                g_inames.add(name)
            if any(isinstance(t, UnrollTag | IlpBaseTag | VectorizeTag) for t in tags):
                unr_ilp_inames[name] = max(1, iname_extents.get(name, 2))
            elif not any(isinstance(t, GroupInameTag | LocalInameTag) for t in tags):
                seq_inames.add(name)
        sub_regs += len(seq_inames)

        b_cnt, b_in_loop, b_trip = _analyze_barriers(
            sub, wg_size=sub_wg, iname_extents=iname_extents
        )
        barrier_count += b_cnt
        barriers_in_loop += b_in_loop
        if b_trip is not None:
            max_barrier_trip = (
                b_trip if max_barrier_trip is None else max(max_barrier_trip, b_trip)
            )

        n_assign = 0
        for insn in sub.instructions:
            if not isinstance(insn, lp.Assignment):
                continue
            n_assign += 1
            unr_factor = 1
            for ln in insn.within_inames:
                if ln in unr_ilp_inames:
                    unr_factor = min(32, unr_factor * unr_ilp_inames[ln])
            n_red = len(_collect_reduction_nodes(insn.expression))
            if not n_red and unr_factor > 1:
                sub_regs += min(16, unr_factor)

            read_subs = _collect_subscripts(insn.expression)
            for pred in getattr(insn, "predicates", ()):
                read_subs.extend(_collect_subscripts(pred))
            write_subs = _collect_subscripts(insn.assignee)

            for subs_list, is_read in ((read_subs, True), (write_subs, False)):
                for snode in subs_list:
                    cls_res, detail = _classify_global_subscript(
                        snode, global_arrays, l0_inames
                    )
                    if cls_res == "coalesced":
                        if is_read:
                            coal_reads += 1
                        else:
                            coal_writes += 1
                    elif cls_res == "strided":
                        if is_read:
                            strided_reads += 1
                        else:
                            strided_writes += 1
                        if detail and len(strided_details) < 6:
                            strided_details.append(
                                f"{'read' if is_read else 'write'} {detail}"
                            )

            wg_inames = [ln for ln in insn.within_inames if ln not in g_inames]
            if flops_total is not None:
                exts = [iname_extents.get(ln) for ln in wg_inames]
                if any(e is None for e in exts):
                    flops_total = None
                elif _dtype_is_inexact(
                    arg_dtypes.get(getattr(insn, "assignee_name", ""))
                ):
                    expr_f = _count_expr_flops(insn.expression, iname_extents)
                    flops_total = (
                        None
                        if expr_f is None
                        else flops_total
                        + float(math.prod(e for e in exts if e is not None)) * expr_f
                    )

            if bytes_total is not None:
                for snode in (*read_subs, *write_subs):
                    agg = getattr(snode.aggregate, "name", None)
                    if agg not in global_arrays:
                        continue
                    itemsize = _dtype_itemsize(arg_dtypes.get(agg)) or 8
                    idx_vars = _expr_vars(snode.index)
                    active_in = [ln for ln in wg_inames if ln in idx_vars]
                    red_in = [
                        v
                        for v in idx_vars
                        if v in sub.inames and v not in g_inames and v not in active_in
                    ]
                    a_exts = [iname_extents.get(ln) for ln in (*active_in, *red_in)]
                    if any(e is None for e in a_exts):
                        bytes_total = None
                        break
                    bytes_total += float(
                        math.prod(e for e in a_exts if e is not None) * itemsize
                    )

        sub_regs += _tile_registers(sub, arg_dtypes, global_arrays, unr_ilp_inames)
        est_regs = max(est_regs, sub_regs + min(16, max(0, n_assign - 4)))

    if barrier_count_override is not None and barrier_count_override > barrier_count:
        barrier_count = int(barrier_count_override)
    wg_size = None if (any_sym_wg or not wg_sizes) else max(wg_sizes)

    est_wgs_per_sm: int | None = None
    est_occ_pct: float | None = None
    warp_tail_waste_pct: float | None = None
    limit_local: int | None = None
    limit_non_local: int | None = None

    if profile.kind == "gpu":
        limit_local = (
            0
            if local_mem_bytes > profile.local_mem_bytes
            else (
                profile.local_mem_bytes // local_mem_bytes
                if local_mem_bytes > 0
                else profile.max_wgs_per_sm
            )
        )
        if wg_size is not None and wg_size > 0:
            eff_threads = math.ceil(wg_size / profile.warp_size) * profile.warp_size
            warp_tail_waste_pct = 100.0 * (1.0 - wg_size / eff_threads)
            if wg_size > profile.max_wg_size:
                est_wgs_per_sm, est_occ_pct, limit_non_local = 0, 0.0, 0
            else:
                regs_per_wg = eff_threads * min(
                    est_regs, profile.max_registers_per_item
                )
                limit_regs = (
                    profile.registers_per_sm // regs_per_wg
                    if (profile.registers_per_sm > 0 and regs_per_wg > 0)
                    else profile.max_wgs_per_sm
                )
                limit_non_local = min(
                    profile.max_threads_per_sm // eff_threads,
                    profile.max_wgs_per_sm,
                    limit_regs,
                )
                est_wgs_per_sm = min(limit_non_local, limit_local)
                est_occ_pct = min(
                    100.0, 100.0 * est_wgs_per_sm * wg_size / profile.max_threads_per_sm
                )

    ai = (
        flops_total / bytes_total
        if (flops_total is not None and bytes_total is not None and bytes_total > 0.0)
        else None
    )
    diags: list[PerfDiagnostic] = []

    if profile.kind == "gpu":
        if local_mem_bytes > 0 and limit_local is not None:
            exceeds = local_mem_bytes > profile.local_mem_bytes
            caps_res = (
                limit_local <= 2
                and (limit_non_local is None or limit_local < limit_non_local)
                and (est_occ_pct is None or est_occ_pct < 25.0 or limit_local <= 1)
            )
            caps_occ = (
                est_occ_pct is not None
                and est_occ_pct < 25.0
                and limit_non_local is not None
                and limit_local < limit_non_local
            )
            if exceeds or caps_res or caps_occ:
                sev = (
                    "high"
                    if (
                        exceeds
                        or limit_local <= 1
                        or (est_occ_pct is not None and est_occ_pct < 25.0)
                    )
                    else "medium"
                )
                occ_desc = (
                    f"{est_occ_pct:.1f}% occupancy"
                    if est_occ_pct is not None
                    else "low occupancy"
                )
                diags.append(
                    PerfDiagnostic(
                        "LOW_OCCUPANCY_LOCAL_MEM",
                        sev,
                        f"__local memory ({local_mem_bytes} B) limits residency "
                        f"to {limit_local} WG/SM ({occ_desc})",
                        f"Device {profile.name} provides {profile.local_mem_bytes} B "
                        f"local memory/SM; {local_mem_bytes} B/WG allows at most "
                        f"{limit_local} resident work-group(s)/SM.",
                        "Shrink per-work-group __local tiles, reuse scratch buffers "
                        "across stages, or split the contraction into smaller passes.",
                    )
                )

        if wg_size is not None and wg_size < profile.warp_size:
            idle_pct = 100.0 * (1.0 - wg_size / profile.warp_size)
            diags.append(
                PerfDiagnostic(
                    "SMALL_WORK_GROUP",
                    "high",
                    f"Work-group size {wg_size} underfills a "
                    f"{profile.warp_size}-lane warp/wavefront",
                    f"Only {wg_size}/{profile.warp_size} SIMD lanes are active "
                    f"({idle_pct:.1f}% lanes idle per issued warp).",
                    f"Map a loop of extent >= {profile.warp_size} onto l.0 "
                    f"(e.g. split(..., {max(64, profile.warp_size)}) + on_items(...)) "
                    "or pack a second dimension onto l.1.",
                )
            )
        elif (
            wg_size is not None
            and wg_size > profile.warp_size
            and warp_tail_waste_pct is not None
            and warp_tail_waste_pct >= 10.0
        ):
            warps_issued = math.ceil(wg_size / profile.warp_size)
            issued_lanes = warps_issued * profile.warp_size
            wasted_lanes = issued_lanes - wg_size
            lower_mult = max(
                profile.warp_size, (wg_size // profile.warp_size) * profile.warp_size
            )
            diags.append(
                PerfDiagnostic(
                    "WARP_TAIL_WASTE",
                    "high" if warp_tail_waste_pct >= 25.0 else "medium",
                    f"Work-group size {wg_size} wastes {warp_tail_waste_pct:.1f}% "
                    f"warp lanes ({wasted_lanes}/{issued_lanes} idle across "
                    f"{warps_issued} warps)",
                    f"On {profile.name} (warp_size={profile.warp_size}), WG={wg_size} "
                    f"occupies {warps_issued} warp(s) ({issued_lanes} lanes) leaving "
                    f"{wasted_lanes} lanes ({warp_tail_waste_pct:.1f}%) masked off.",
                    f"Choose a work-group size that is a multiple of "
                    f"{profile.warp_size} (e.g. {lower_mult} or {issued_lanes}) via "
                    "split/coarsening or multi-box work-group packing.",
                )
            )

        if strided_reads > 0 or strided_writes > 0:
            examples = "; ".join(strided_details[:3])
            ex_s = f": {examples}." if examples else "."
            diags.append(
                PerfDiagnostic(
                    "UNCOALESCED_GLOBAL_ACCESS",
                    "high",
                    f"Uncoalesced global access ({strided_reads} strided reads, "
                    f"{strided_writes} strided writes on l.0)",
                    f"Detected {strided_reads} strided global read(s) and "
                    f"{strided_writes} strided global write(s){ex_s}",
                    "Map l.0 to the innermost (unit-stride) array dimension, "
                    "transpose layout, or stage a coalesced tile through __local.",
                )
            )

    if profile.kind != "wasm" and (
        private_mem_bytes > profile.private_spill_threshold_bytes
        or est_regs > profile.register_spill_threshold
    ):
        spills = (
            private_mem_bytes > profile.private_spill_threshold_bytes
            or est_regs > profile.max_registers_per_item
        )
        diags.append(
            PerfDiagnostic(
                "REGISTER_SPILL_RISK",
                "high" if profile.kind == "gpu" and spills else "medium",
                f"A thread needs about {est_regs} registers of 32 bits (an estimate) "
                f"and {private_mem_bytes} B of __private arrays",
                f"A thread has {profile.max_registers_per_item} registers. What does "
                "not fit, or is over "
                f"{profile.private_spill_threshold_bytes} B of __private, goes to "
                "memory."
                if spills
                else f"It fits in the {profile.max_registers_per_item} registers of a "
                f"thread. Over {profile.register_spill_threshold}, fewer threads run "
                "at once.",
                "Flatten per-item scratch arrays into work-group/global parallelism "
                "or move shared scratch into a tiled __local buffer; take a smaller "
                "register tile.",
            )
        )

    dyn_priv_hits = (
        _find_dynamic_private_array_indices(subs, hints=hints)
        if profile.kind != "wasm"
        else ()
    )
    for arr_name, elem_count, arr_bytes, dyn_loops in dyn_priv_hits:
        loops_str = ", ".join(dyn_loops)
        diags.append(
            PerfDiagnostic(
                "DYNAMIC_PRIVATE_ARRAY_INDEX",
                "high",
                f"Private/register array '{arr_name}' ({elem_count} elems, "
                f"{arr_bytes} B) indexed dynamically by non-unrolled: {loops_str}",
                f"Subscripting __private array '{arr_name}' with runtime loop "
                f"variable(s) ({loops_str}) prevents register promotion and forces "
                "local-stack spills on every access.",
                f"Unroll the indexing loop(s) ({loops_str}) via .unroll(...) or "
                ".tag({loop: 'unr'}) so every subscript is a compile-time constant.",
            )
        )

    est_v128_regs: int | None = None
    est_memory_mb: float | None = None
    vec_loops = unvec_reductions = scalar_transcendentals = 0
    if profile.kind == "wasm":
        (
            est_v128_regs,
            est_memory_mb,
            vec_loops,
            unvec_reductions,
            scalar_transcendentals,
            wasm_diags,
        ) = _analyze_wasm_subkernels(
            t_unit,
            subs,
            profile=profile,
            hints=hints,
            exactness=exactness,
            max_memory_mb=max_memory_mb,
        )
        diags.extend(wasm_diags)

    if (
        barriers_in_loop >= 2
        or (
            barriers_in_loop >= 1
            and max_barrier_trip is not None
            and max_barrier_trip >= 8
        )
        or barrier_count >= 12
    ):
        trip_s = (
            f" (enclosing trip count ~{max_barrier_trip})."
            if max_barrier_trip is not None
            else "."
        )
        diags.append(
            PerfDiagnostic(
                "EXCESSIVE_BARRIERS",
                "high" if (barriers_in_loop >= 4 or barrier_count >= 24) else "medium",
                f"High barrier overhead ({barrier_count} total, "
                f"{barriers_in_loop} inside sequential loops)",
                f"Found {barrier_count} work-group barrier(s) with "
                f"{barriers_in_loop} inside sequential loop nest(s){trip_s}",
                "Fuse consecutive local-memory stages, increase work per barrier via "
                "tiling/coarsening, or avoid unnecessary __local synchronization.",
            )
        )

    score = _compute_score(
        profile=profile,
        wg_size=wg_size,
        est_occ_pct=est_occ_pct,
        local_mem_bytes=local_mem_bytes,
        private_mem_bytes=private_mem_bytes,
        est_regs=est_regs,
        coal_reads=coal_reads,
        strided_reads=strided_reads,
        coal_writes=coal_writes,
        strided_writes=strided_writes,
        barrier_count=barrier_count,
        barriers_in_loop=barriers_in_loop,
        arithmetic_intensity=ai,
        est_v128_regs=est_v128_regs,
        est_memory_mb=est_memory_mb,
        max_memory_mb=max_memory_mb,
        vec_loops=vec_loops,
        unvec_reductions=unvec_reductions,
        scalar_transcendentals=scalar_transcendentals,
    )
    if dyn_priv_hits:
        score = round(score * (0.55 ** len(dyn_priv_hits)), 2)

    return CostModelReport(
        kernel_name=resolved_name,
        target=target,
        device=profile,
        wg_size=wg_size,
        local_mem_bytes=local_mem_bytes,
        private_mem_bytes=private_mem_bytes,
        estimated_registers_per_item=est_regs,
        estimated_wgs_per_sm=est_wgs_per_sm,
        estimated_occupancy_pct=est_occ_pct,
        barrier_count=barrier_count,
        coalesced_global_reads=coal_reads,
        strided_global_reads=strided_reads,
        coalesced_global_writes=coal_writes,
        strided_global_writes=strided_writes,
        estimated_flops_per_wg=flops_total,
        estimated_global_bytes_per_wg=bytes_total,
        arithmetic_intensity=ai,
        score=score,
        warnings=tuple(diags),
        buildable=True,
        error=None,
        estimated_v128_regs=est_v128_regs,
        estimated_memory_mb=est_memory_mb,
        vectorized_loops=vec_loops,
        unvectorized_reductions=unvec_reductions,
        warp_tail_waste_pct=warp_tail_waste_pct,
    )


def _find_dynamic_private_array_indices(
    subs: Iterable[Any], *, hints: Mapping[str, int] | None = None
) -> tuple[tuple[str, int, int, tuple[str, ...]], ...]:
    """Detect ``__private`` arrays (size > 2) indexed by non-unrolled loop inames."""
    import loopy as lp
    from loopy.kernel.data import UnrollTag
    from loopy.symbolic import get_dependencies

    from loopty.ir.expr import VAR_TYPES

    hits: dict[str, tuple[int, int, set[str]]] = {}
    hmap = dict(hints or {})
    for sub in subs:
        priv_arrays: dict[str, tuple[int, int]] = {}
        for name, tv in sub.temporary_variables.items():
            if tv.address_space != lp.AddressSpace.PRIVATE or not getattr(
                tv, "shape", ()
            ):
                continue
            elem_count = 1
            for ax in tv.shape:
                val = _eval_int_expr(ax, hmap)
                elem_count = (
                    elem_count * val
                    if (val is not None and val > 0)
                    else max(elem_count, 2)
                )
            if elem_count > 2:
                itemsize = _dtype_itemsize(getattr(tv, "dtype", None)) or 4
                priv_arrays[name] = (elem_count, elem_count * itemsize)
        if not priv_arrays:
            continue

        all_inames = set(sub.all_inames())
        const_inames: set[str] = set()
        for iname in all_inames:
            if sub.iname_tags_of_type(iname, UnrollTag):
                const_inames.add(iname)
                continue
            try:
                if sub.get_constant_iname_length(iname) == 1:
                    const_inames.add(iname)
            except Exception:  # noqa: BLE001
                pass

        for insn in sub.instructions:
            for root in (
                *getattr(insn, "assignees", ()),
                getattr(insn, "expression", None),
            ):
                for node in _collect_subscripts(root):
                    if (
                        not isinstance(node.aggregate, VAR_TYPES)
                        or node.aggregate.name not in priv_arrays
                    ):
                        continue
                    idx_deps = {
                        d
                        for d in get_dependencies(node.index)
                        if d in all_inames and d not in const_inames
                    }
                    if idx_deps:
                        aname = node.aggregate.name
                        ec, nb = priv_arrays[aname]
                        hits.setdefault(aname, (ec, nb, set()))[2].update(idx_deps)

    return tuple(
        (n, ec, nb, tuple(sorted(ls))) for n, (ec, nb, ls) in sorted(hits.items())
    )


def _compute_score(
    *,
    profile: DeviceProfile,
    wg_size: int | None,
    est_occ_pct: float | None,
    local_mem_bytes: int,
    private_mem_bytes: int,
    est_regs: int,
    coal_reads: int,
    strided_reads: int,
    coal_writes: int,
    strided_writes: int,
    barrier_count: int,
    barriers_in_loop: int,
    arithmetic_intensity: float | None,
    est_v128_regs: int | None = None,
    est_memory_mb: float | None = None,
    max_memory_mb: float | None = None,
    vec_loops: int = 0,
    unvec_reductions: int = 0,
    scalar_transcendentals: int = 0,
) -> float:
    roof_bonus = (
        1.0 + 0.5 * math.log1p(arithmetic_intensity)
        if (arithmetic_intensity is not None and arithmetic_intensity > 0.0)
        else 1.0
    )
    if profile.kind == "wasm":
        vec_bonus = (1.45 if profile.relaxed_simd else 1.25) if vec_loops > 0 else 1.0
        v128_limit = profile.v128_regs or 16
        v128_f = (
            1.0 / (1.0 + 0.5 * (est_v128_regs - v128_limit))
            if (est_v128_regs is not None and est_v128_regs > v128_limit)
            else 1.0
        )
        budget_mb = (
            max_memory_mb
            if max_memory_mb is not None
            else (profile.default_memory_budget_mb or 128.0)
        )
        mem_f = (
            0.1 if (est_memory_mb is not None and est_memory_mb > budget_mb) else 1.0
        )
        return float(
            100.0
            * vec_bonus
            / (1.0 + 2.0 * unvec_reductions)
            * v128_f
            * mem_f
            / (1.0 + 0.4 * scalar_transcendentals)
            * roof_bonus
        )

    total_strided = strided_reads + strided_writes
    total_global = coal_reads + coal_writes + total_strided
    coal_f = (
        1.0 / (1.0 + 4.0 * total_strided / total_global) if total_global > 0 else 1.0
    )

    reg_f = 1.0
    if private_mem_bytes > profile.private_spill_threshold_bytes:
        reg_f /= 1.0 + 1.5 * private_mem_bytes / max(
            1, profile.private_spill_threshold_bytes
        )
    if est_regs > profile.register_spill_threshold:
        reg_f /= 1.0 + (est_regs - profile.register_spill_threshold) / 64.0
    barrier_f = 1.0 / (1.0 + 0.02 * barrier_count + 0.12 * barriers_in_loop)

    occ_f = 1.0
    if profile.kind == "gpu":
        if est_occ_pct is not None:
            occ_f = (
                0.01
                if est_occ_pct <= 0.0
                else (0.05 + 0.95 * ((est_occ_pct / 100.0) ** 0.6))
            )
            if wg_size is not None and wg_size < profile.warp_size:
                occ_f *= max(1, wg_size) / profile.warp_size
        else:
            occ_f = 0.5
        if local_mem_bytes > profile.local_mem_bytes:
            occ_f *= 0.05
    return float(100.0 * occ_f * coal_f * reg_f * barrier_f * roof_bonus)
