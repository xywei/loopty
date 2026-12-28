"""Algorithmic metrics, Little's-Law concurrency model, and ``analyze_roofline``."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from loopty.perf.roofline.ast_isl import (
    _collect_reductions_generic,
    _collect_subscripts_generic,
    _count_term_expr_flops,
    _dtype_itemsize_and_kind,
    _eval_dim_with_defaults,
    _eval_symbolic_int,
    _expr_vars_generic,
    _fix_isl_set,
    _isl_dim_extents,
    _isl_set_cardinality,
)
from loopty.perf.roofline.pipes import (
    _ContractionInfo,
    _detect_contractions,
    _detect_emitted_and_best_pipe,
    _handle_axis_name,
    _schedule_step_names_and_kwargs,
)
from loopty.perf.roofline.profiles import (
    HardwareProfile,
    resolve_hardware_profile,
)
from loopty.perf.roofline.types import (
    AlgorithmicLayer,
    ISAPipeLayer,
    LittlesLawAnalysis,
    RooflineReport,
    ScheduledLayer,
)


def _unwrap_term_and_sched(obj: Any) -> tuple[Any, Any | None, str, str]:
    """Return ``(term, schedule_or_None, target, kernel_name)``."""
    from loopty.backends.compiled import Compiled
    from loopty.ir.kernel import Kernel
    from loopty.ir.term import Term
    from loopty.pipeline.launches import LaunchPlan
    from loopty.schedule import Schedule

    if isinstance(obj, Schedule):
        if getattr(obj.source, "is_generic", False):
            raise TypeError(
                "Cannot analyze a generic Schedule with unbound DType/Const; "
                "call schedule.specialize(...) first."
            )
        return obj.term, obj, obj.target, obj.term.name
    if isinstance(obj, Compiled):
        return (
            obj._term,
            (obj._source if isinstance(obj._source, Schedule) else None),
            obj._target,
            obj._term.name,
        )
    if isinstance(obj, LaunchPlan):
        sc = obj._checked_schedule()
        return sc.term, sc, sc.target, sc.term.name
    if isinstance(obj, Kernel):
        if getattr(obj, "is_generic", False):
            raise TypeError(
                "Cannot analyze a generic @kernel with unbound DType/Const; "
                "call kernel.specialize(...) first."
            )
        return obj.term, None, "opencl", obj.term.name
    if isinstance(obj, Term):
        return obj, None, "opencl", obj.name
    raise TypeError(
        "Expected a Schedule, Kernel, Term, Compiled, or LaunchPlan; "
        f"got {type(obj).__name__}"
    )


def _array_shape_elements(
    arr_type: Any, shape_map: dict[str, int], defaulted: set[str]
) -> int:
    axes = getattr(arr_type, "axes", ()) or ()
    return (
        math.prod(_eval_dim_with_defaults(ax, shape_map, defaulted) for ax in axes)
        if axes
        else 1
    )


def _projected_access_elements(
    dom_concrete: Any,
    idx_tuple: tuple[Any, ...],
    *,
    cap: int | None = None,
) -> int:
    """Volume of unique ``dom_concrete`` points projected onto vars in ``idx_tuple``.

    When ``cap`` is supplied, indirect subscripts return ``cap`` and the
    projected volume is capped at ``cap`` (compulsory footprint mode).
    """
    import islpy as isl

    if not idx_tuple:
        return 1
    used_vars: set[str] = set()
    for ix in idx_tuple:
        if cap is not None and _collect_subscripts_generic(ix):
            return cap
        used_vars |= _expr_vars_generic(ix)
    dim_extents = _isl_dim_extents(dom_concrete)
    in_dom_vars = [v for v in dim_extents if v in used_vars]
    if not in_dom_vars:
        return 1
    try:
        all_names = list(dom_concrete.get_var_names(isl.dim_type.set))
        keep = set(in_dom_vars)
        if len(keep) == len(all_names):
            vol = _isl_set_cardinality(dom_concrete)
        else:
            proj = dom_concrete
            for d in range(len(all_names) - 1, -1, -1):
                if all_names[d] not in keep:
                    proj = proj.project_out(isl.dim_type.set, d, 1)
            vol = _isl_set_cardinality(proj)
    except Exception:  # noqa: BLE001
        vol = math.prod(dim_extents[v] for v in in_dom_vars)
    vol = max(1, vol)
    return min(cap, vol) if cap is not None else vol


def _access_footprint_elements(
    stmt_set_concrete: Any, idx_tuple: tuple[Any, ...], arr_total_elems: int
) -> int:
    return _projected_access_elements(stmt_set_concrete, idx_tuple, cap=arr_total_elems)


def _compute_algorithmic_metrics(
    term: Any,
    shape_map: dict[str, int],
    defaulted: set[str],
    *,
    assumptions: Any = None,
) -> tuple[float, float, dict[str, int], dict[str, int], dict[str, int]]:
    """Return ``(flops, compulsory_bytes, iter_vols, read_bytes, write_bytes)``."""
    from loopty.ir.term import ArrType

    arr_types = {name: typ for name, typ in term.params if isinstance(typ, ArrType)}
    arr_total_elems = {
        a: _array_shape_elements(t, shape_map, defaulted) for a, t in arr_types.items()
    }
    arr_itemsize = {
        a: _dtype_itemsize_and_kind(t.dtype)[0] for a, t in arr_types.items()
    }

    total_flops = 0.0
    iter_vols: dict[str, int] = {}
    read_unique: dict[str, int] = {}
    write_unique: dict[str, int] = {}

    def _bump(bucket: dict[str, int], aname: str, elems: int) -> None:
        bucket[aname] = min(arr_total_elems[aname], max(bucket.get(aname, 0), elems))

    for stmt in term.stmts:
        stmt_set = _fix_isl_set(
            stmt.domain, shape_map, defaulted, assumptions=assumptions
        )
        stmt_card = _isl_set_cardinality(stmt_set)
        iter_vols[stmt.id] = stmt_card

        stmt_flops = _count_term_expr_flops(
            stmt.expr,
            shape_map,
            defaulted,
            assumptions=assumptions,
            outer_card=stmt_card,
        )
        stmt_kind = getattr(stmt, "kind", "assign")
        if stmt_kind == "add" or (stmt_kind == "accumulate" and stmt_flops == 0.0):
            stmt_flops += float(stmt_card)
        total_flops += stmt_flops

        w_arr = stmt.assignee.array
        if w_arr in arr_types:
            w_elems = _access_footprint_elements(
                stmt_set, stmt.assignee.indices, arr_total_elems[w_arr]
            )
            _bump(write_unique, w_arr, w_elems)
            if stmt_kind in ("add", "accumulate"):
                _bump(read_unique, w_arr, w_elems)

        reds = _collect_reductions_generic(stmt.expr)
        sites = (
            [
                (
                    _fix_isl_set(
                        r.domain, shape_map, defaulted, assumptions=assumptions
                    ),
                    r.body,
                )
                for r in reds
            ]
            if reds
            else [(stmt_set, stmt.expr)]
        )
        for dom_s, expr_s in sites:
            for aname, idx_t in _collect_subscripts_generic(expr_s):
                if aname in arr_types:
                    _bump(
                        read_unique,
                        aname,
                        _access_footprint_elements(
                            dom_s, idx_t, arr_total_elems[aname]
                        ),
                    )

    read_bytes = {a: e * arr_itemsize[a] for a, e in read_unique.items()}
    write_bytes = {a: e * arr_itemsize[a] for a, e in write_unique.items()}
    compulsory_bytes = float(sum(read_bytes.values()) + sum(write_bytes.values()))
    if compulsory_bytes <= 0.0:
        compulsory_bytes = float(
            sum(arr_total_elems[a] * arr_itemsize[a] for a in arr_types)
        )
    return total_flops, max(1.0, compulsory_bytes), iter_vols, read_bytes, write_bytes


def _estimate_grid_and_barriers(
    term: Any,
    sched: Any | None,
    profile: HardwareProfile,
    shape_map: dict[str, int],
    defaulted: set[str],
    *,
    code: str | None = None,
) -> dict[str, Any]:
    """Inspect schedule/Loopy IR for grid WGs, wg_size, load width, ILP, barriers."""
    from loopty.ir.term import ArrType
    from loopty.perf.cost_model import analyze_schedule

    steps = _schedule_step_names_and_kwargs(sched) if sched is not None else []
    step_names = {m for m, _, _ in steps}
    code_s = code or ""

    cm = None
    if sched is not None:
        try:
            cm = analyze_schedule(
                sched, device=profile.cost_model_device, shape_hints=shape_map
            )
        except Exception:  # noqa: BLE001
            cm = None

    wg_size = cm.wg_size if cm is not None else None
    local_mem_bytes = cm.local_mem_bytes if cm is not None else 0
    private_mem_bytes = cm.private_mem_bytes if cm is not None else 0
    est_wgs_per_sm = cm.estimated_wgs_per_sm if cm is not None else None
    est_occ_pct = cm.estimated_occupancy_pct if cm is not None else None
    warp_tail_waste_pct = cm.warp_tail_waste_pct if cm is not None else None
    coal_reads = cm.coalesced_global_reads if cm is not None else 0
    strided_reads = cm.strided_global_reads if cm is not None else 0
    coal_writes = cm.coalesced_global_writes if cm is not None else 0
    strided_writes = cm.strided_global_writes if cm is not None else 0
    static_barriers = cm.barrier_count if cm is not None else 0

    grid_workgroups = 1
    dynamic_barriers = static_barriers
    unroll_prod = 1
    unroll_factors: dict[str, int] = {}
    mapped_hw_inames: set[str] = set()
    vec_lanes = 1

    if sched is not None and getattr(sched, "buildable", (False, ""))[0]:
        try:
            import loopy as lp
            from loopy.kernel.data import (
                GroupInameTag,
                IlpBaseTag,
                LocalInameTag,
                UnrollTag,
                VectorizeTag,
            )

            t_unit = sched.kernel
            sub = t_unit.default_entrypoint
            g_dims, _ = sub.get_grid_size_upper_bounds_as_exprs(t_unit.callables_table)
            if g_dims:
                grid_workgroups = max(
                    1,
                    math.prod(
                        _eval_dim_with_defaults(gd, shape_map, defaulted, fallback=1)
                        for gd in g_dims
                    ),
                )

            iname_extents: dict[str, int] = {}
            for dom in sub.domains:
                iname_extents.update(
                    _isl_dim_extents(_fix_isl_set(dom, shape_map, defaulted))
                )

            for name, iname in sub.inames.items():
                ext = iname_extents.get(name, 1)
                for tag in iname.tags:
                    if isinstance(tag, GroupInameTag | LocalInameTag):
                        mapped_hw_inames.add(name)
                    if isinstance(tag, VectorizeTag):
                        vec_lanes = max(vec_lanes, max(1, ext))
                    elif isinstance(tag, UnrollTag | IlpBaseTag):
                        eff_ext = max(1, min(ext, 16))
                        unroll_factors[name] = max(unroll_factors.get(name, 1), eff_ext)
                        base_ax = re.sub(r"(?:_\d+)?_inner$", "", name)
                        if base_ax and base_ax != name:
                            unroll_factors[base_ax] = max(
                                unroll_factors.get(base_ax, 1), eff_ext
                            )
                        unroll_prod = min(16, unroll_prod * eff_ext)

            dyn_priv = {
                m.group(1)
                for w in (cm.warnings if cm is not None else ())
                if w.code == "DYNAMIC_PRIVATE_ARRAY_INDEX"
                and (m := re.search(r"'([^']+)'", w.summary))
            }
            for tv_name, tv in sub.temporary_variables.items():
                if (
                    getattr(tv, "address_space", None) == lp.AddressSpace.PRIVATE
                    and tv_name not in dyn_priv
                ):
                    tv_shape = getattr(tv, "shape", ())
                    if isinstance(tv_shape, tuple) and tv_shape:
                        dims = [_eval_symbolic_int(d, shape_map) for d in tv_shape]
                        if all(d is not None and d > 0 for d in dims):
                            n_acc = math.prod(d for d in dims if d is not None)
                            if n_acc >= 2:
                                unroll_prod = max(unroll_prod, min(16, int(n_acc)))

            def _is_seq(nm: str) -> bool:
                ino = sub.inames.get(nm)
                return ino is None or not any(
                    isinstance(t, GroupInameTag | LocalInameTag | UnrollTag)
                    for t in ino.tags
                )

            lin = getattr(sub, "linearization", None)
            if lin is not None:
                dyn = 0
                loop_stack: list[str] = []
                for item in lin:
                    cname = type(item).__name__
                    if cname == "EnterLoop":
                        loop_stack.append(item.iname)
                    elif cname == "LeaveLoop" and loop_stack:
                        loop_stack.pop()
                    elif cname == "Barrier":
                        dyn += math.prod(
                            max(1, iname_extents.get(ln, 1))
                            for ln in loop_stack
                            if _is_seq(ln)
                        )
                dynamic_barriers = max(static_barriers, dyn)
            elif static_barriers > 0:
                local_vars = {
                    n
                    for n, tv in sub.temporary_variables.items()
                    if getattr(tv, "address_space", None) == lp.AddressSpace.LOCAL
                }
                if local_vars:
                    insn_by_id = {i.id: i for i in sub.instructions}
                    dyn = 0
                    counted: set[str] = set()
                    for insn in sub.instructions:
                        r_loc = set(insn.read_dependency_names()) & local_vars
                        w_loc = set(insn.write_dependency_names()) & local_vars
                        if not (r_loc or w_loc):
                            continue
                        for dep_id in getattr(insn, "depends_on", ()) or ():
                            src = insn_by_id.get(dep_id)
                            if src is None or src.id == insn.id:
                                continue
                            src_w = set(src.write_dependency_names()) & local_vars
                            src_r = set(src.read_dependency_names()) & local_vars
                            if (src_w & (r_loc | w_loc)) or (src_r & w_loc):
                                if insn.id not in counted:
                                    counted.add(insn.id)
                                    dyn += math.prod(
                                        max(1, iname_extents.get(ln, 1))
                                        for ln in (
                                            insn.within_inames & src.within_inames
                                        )
                                        if _is_seq(ln)
                                    )
                                break
                    dynamic_barriers = max(static_barriers, dyn)
        except Exception:  # noqa: BLE001
            pass
    elif sched is None and profile.kind == "gpu" and term.stmts:
        grid_workgroups = max(
            1,
            _isl_set_cardinality(
                _fix_isl_set(term.stmts[0].domain, shape_map, defaulted)
            ),
        )

    elem_bytes = [
        _dtype_itemsize_and_kind(t.dtype)[0]
        for _, t in term.params
        if isinstance(t, ArrType)
    ]
    base_elem_bytes = min(elem_bytes) if elem_bytes else 4
    load_bytes = base_elem_bytes * max(1, vec_lanes)
    if "_mm512_" in code_s or "__m512" in code_s:
        load_bytes = max(load_bytes, 64)
    elif "_mm256_" in code_s or "__m256" in code_s:
        load_bytes = max(load_bytes, 32)
    elif any(
        tok in code_s
        for tok in (
            "float4",
            "double2",
            "int4",
            "v128.load",
            "wasm_v128_load",
            "__m128",
        )
    ):
        load_bytes = max(load_bytes, 16)
    elif {"simd", "vectorize", "tile_waterfall"} & step_names:
        for m, a, kw in steps:
            if m == "vectorize":
                w = a[1] if (len(a) >= 2 and isinstance(a[1], int)) else kw.get("width")
                if isinstance(w, int):
                    load_bytes = max(load_bytes, base_elem_bytes * w)
        if profile.kind in ("cpu", "wasm"):
            load_bytes = max(load_bytes, profile.native_simd_bits // 8)
    elif "mma_tile" in step_names or "wmma::" in code_s:
        load_bytes = max(load_bytes, 16)
    load_bytes = min(profile.vector_load_max_bytes, max(1, load_bytes))

    if code_s:
        code_barriers = len(re.findall(r"\b(?:barrier|__syncthreads)\s*\(", code_s))
        static_barriers = max(static_barriers, code_barriers)
        dynamic_barriers = max(dynamic_barriers, code_barriers)

    split_factors: dict[str, int] = {}
    for m, a, kw in steps:
        if m == "split" and len(a) >= 2 and isinstance(a[1], int):
            ax = _handle_axis_name(a[0])
            split_factors[ax] = max(split_factors.get(ax, 1), int(a[1]))
        elif m == "tile" and len(a) >= 4:
            for h, f in ((a[0], a[2]), (a[1], a[3])):
                if isinstance(f, int):
                    ax = _handle_axis_name(h)
                    split_factors[ax] = max(split_factors.get(ax, 1), int(f))
        elif m in ("unroll", "ilp") and len(a) >= 1:
            ax = _handle_axis_name(a[0])
            uf = kw.get("factor") if m == "unroll" else None
            eff = (
                int(uf)
                if (isinstance(uf, int) and uf > 1)
                else split_factors.get(ax, 1)
            )
            if eff > 1:
                unroll_factors[ax] = max(unroll_factors.get(ax, 1), eff)
                unroll_prod = max(unroll_prod, min(16, eff))
        elif m == "mma_tile":
            for k_ax in ("m", "n", "k"):
                split_factors[f"_mma_{k_ax}"] = int(kw.get(k_ax, 16))
        elif m == "tile_waterfall":
            widths = kw.get("widths") or (a[1] if len(a) > 1 else (4,))
            if isinstance(widths, Sequence) and widths:
                split_factors["_waterfall"] = max(int(w) for w in widths)

    if code_s:
        for m_unr in re.finditer(r"#pragma\s+unroll\s+(\d+)", code_s):
            unroll_prod = max(unroll_prod, min(16, int(m_unr.group(1))))

    if (
        warp_tail_waste_pct is None
        and profile.kind == "gpu"
        and wg_size is not None
        and wg_size > 0
        and profile.warp_size > 0
    ):
        eff_lanes = math.ceil(wg_size / profile.warp_size) * profile.warp_size
        warp_tail_waste_pct = 100.0 * (1.0 - wg_size / eff_lanes)

    return {
        "cm": cm,
        "wg_size": wg_size,
        "local_mem_bytes": local_mem_bytes,
        "private_mem_bytes": private_mem_bytes,
        "est_wgs_per_sm": est_wgs_per_sm,
        "est_occ_pct": est_occ_pct,
        "warp_tail_waste_pct": warp_tail_waste_pct,
        "coal_reads": coal_reads,
        "strided_reads": strided_reads,
        "coal_writes": coal_writes,
        "strided_writes": strided_writes,
        "static_barriers": static_barriers,
        "dynamic_barriers": dynamic_barriers,
        "grid_workgroups": grid_workgroups,
        "load_bytes": load_bytes,
        "ilp": min(4.0, float(max(1, unroll_prod))),
        "split_factors": split_factors,
        "unroll_factors": unroll_factors,
        "mapped_hw_inames": mapped_hw_inames,
    }


def _compute_littles_law(
    profile: HardwareProfile,
    sched_info: Mapping[str, Any],
    *,
    scheduled_bytes: float,
    compute_time_us: float,
) -> LittlesLawAnalysis:
    """Compute Little's-Law bytes-in-flight, utilization, and bottleneck regime."""
    load_bytes = int(sched_info["load_bytes"])
    load_bits = load_bytes * 8
    grid_wgs = max(1, int(sched_info["grid_workgroups"]))
    wg_size = sched_info["wg_size"]
    est_wgs_per_sm = sched_info["est_wgs_per_sm"]
    ilp = float(sched_info["ilp"])
    dyn_barriers = int(sched_info["dynamic_barriers"])

    total_strided = int(sched_info["strided_reads"]) + int(sched_info["strided_writes"])
    total_acc = (
        int(sched_info["coal_reads"]) + int(sched_info["coal_writes"]) + total_strided
    )
    coalescing_eff = (
        max(0.125, 1.0 - 0.85 * (total_strided / total_acc)) if total_acc > 0 else 1.0
    )

    if profile.kind == "gpu":
        active_sms = min(profile.num_sms, grid_wgs)
        eff_wg = wg_size if (wg_size is not None and wg_size > 0) else profile.warp_size
        warps_per_wg = max(1, math.ceil(eff_wg / profile.warp_size))
        wgs_per_sm_avail = max(1, math.ceil(grid_wgs / max(1, active_sms)))
        max_res_wgs = (
            max(1, int(est_wgs_per_sm))
            if (est_wgs_per_sm is not None and est_wgs_per_sm > 0)
            else max(1, profile.max_warps_per_sm // warps_per_wg)
        )
        active_warps = active_sms * min(wgs_per_sm_avail, max_res_wgs) * warps_per_wg
        active_lanes = min(profile.warp_size, eff_wg)
        bytes_per_issue = float(active_lanes * load_bytes) * (
            coalescing_eff if coalescing_eff < 0.5 else 1.0
        )
        bytes_in_flight = float(active_warps) * ilp * bytes_per_issue
    else:
        active_sms = min(profile.num_sms, max(1, grid_wgs))
        active_warps = active_sms * max(1, load_bytes // 4)
        prefetch_lines = 4.0 if profile.kind == "cpu" else 2.0
        bytes_in_flight = (
            float(active_sms)
            * max(1.0, ilp)
            * prefetch_lines
            * float(profile.cache_line_bytes)
        )

    bdp = profile.bandwidth_delay_product_bytes
    utilization = min(1.0, bytes_in_flight / max(1.0, bdp))
    latency_limited_gb_s = min(
        profile.peak_bw_gb_s, bytes_in_flight / max(1e-9, profile.dram_latency_ns)
    )
    barrier_us = profile.barrier_latency_us * float(dyn_barriers)
    launch_us = profile.launch_latency_us
    floor_us = barrier_us + launch_us
    eff_bw = max(1e-6, min(profile.peak_bw_gb_s * coalescing_eff, latency_limited_gb_s))
    mem_time_us = scheduled_bytes / (eff_bw * 1e3)
    body_time_us = max(compute_time_us, mem_time_us)

    if floor_us > body_time_us and floor_us > 0.0:
        regime = "barrier_launch_bound"
        diagnosis = (
            f"Barrier/launch overhead ({barrier_us:.2f} us for {dyn_barriers} dynamic "
            f"barriers + {launch_us:.2f} us launch) dominates body time "
            f"({body_time_us:.2f} us)."
        )
    elif mem_time_us >= compute_time_us:
        if utilization < 0.55:
            regime = "latency_bound"
            reasons: list[str] = []
            if profile.kind == "gpu" and active_sms < profile.num_sms:
                reasons.append(
                    f"underfilled grid ({grid_wgs} WGs on {profile.num_sms} SMs)"
                )
            if load_bits < profile.native_simd_bits:
                reasons.append(
                    f"narrow {load_bits}-bit loads "
                    f"(device supports {profile.native_simd_bits}-bit vector loads)"
                )
            if dyn_barriers >= 8:
                reasons.append(f"{dyn_barriers} dynamic loop barriers")
            if coalescing_eff < 0.8:
                reasons.append(
                    f"strided global access ({100.0 * coalescing_eff:.0f}% coalescing)"
                )
            why = "; ".join(reasons) or "insufficient bytes in flight"
            diagnosis = (
                f"Little's-Law latency bound: only {bytes_in_flight:,.0f} B in flight "
                f"vs {bdp:,.0f} B bandwidth-delay product "
                f"({100.0 * utilization:.1f}% BW saturation, "
                f"~{latency_limited_gb_s:,.1f} GB/s) due to {why}."
            )
        else:
            regime = "bandwidth_bound"
            diagnosis = (
                f"True memory-bandwidth bound at {eff_bw:,.1f} GB/s "
                f"(Little's-Law utilization {100.0 * utilization:.1f}%, "
                f"coalescing {100.0 * coalescing_eff:.0f}%)."
            )
    else:
        regime = "compute_pipe_bound"
        diagnosis = (
            f"Compute-pipe bound ({compute_time_us:.2f} us compute vs "
            f"{mem_time_us:.2f} us memory); Little's-Law utilization "
            f"{100.0 * utilization:.1f}%."
        )

    return LittlesLawAnalysis(
        cache_line_bytes=profile.cache_line_bytes,
        load_width_bits=load_bits,
        load_bytes=load_bytes,
        coalescing_efficiency=coalescing_eff,
        grid_workgroups=grid_wgs,
        active_sms=active_sms,
        active_warps_or_lanes=active_warps,
        ilp=ilp,
        bytes_in_flight=bytes_in_flight,
        bandwidth_delay_product_bytes=bdp,
        littles_law_utilization=utilization,
        latency_limited_gb_s=latency_limited_gb_s,
        dynamic_barriers=dyn_barriers,
        barrier_overhead_us=barrier_us,
        launch_overhead_us=launch_us,
        regime=regime,
        diagnosis=diagnosis,
    )


def _estimate_scheduled_global_bytes(
    term: Any,
    compulsory_bytes: float,
    contractions: list[_ContractionInfo],
    sched_info: Mapping[str, Any],
    shape_map: dict[str, int],
    defaulted: set[str],
    *,
    read_bytes: Mapping[str, int] | None = None,
    write_bytes: Mapping[str, int] | None = None,
    assumptions: Any = None,
) -> float:
    """Estimate scheduled global bytes moved, accounting for tiling reuse & gathers."""
    from loopty.ir.term import ArrType

    arr_types = {name: typ for name, typ in term.params if isinstance(typ, ArrType)}
    split_factors: Mapping[str, int] = sched_info["split_factors"]
    unroll_factors: Mapping[str, int] = sched_info.get("unroll_factors", {})
    local_mem = int(sched_info["local_mem_bytes"])
    extra_bytes = 0.0

    for c in contractions:
        if not c.is_2d_matmul:
            continue
        stmt = term.stmt(c.stmt_id)
        reds = _collect_reductions_generic(stmt.expr)
        cset = _fix_isl_set(
            reds[0].domain if reds else stmt.domain,
            shape_map,
            defaulted,
            assumptions=assumptions,
        )
        iter_vol = float(_isl_set_cardinality(cset))
        if iter_vol <= 0:
            continue
        axis_reuse = [
            max(split_factors.get(ax, 1), unroll_factors.get(ax, 1))
            for ax in c.output_axes
        ]
        max_tile = max(axis_reuse) if axis_reuse else 1
        if "_mma_m" in split_factors:
            tile_reuse = float(max(16, split_factors["_mma_m"]))
        elif local_mem > 0:
            tile_reuse = max(8.0, float(max_tile if max_tile > 1 else 16))
        elif max_tile > 1:
            tile_reuse = (4.0 if unroll_factors else 1.0) * float(max_tile)
        else:
            tile_reuse = 4.0
        lhs_sz = _dtype_itemsize_and_kind(
            getattr(arr_types.get(c.lhs_array), "dtype", None)
        )[0]
        rhs_sz = _dtype_itemsize_and_kind(
            getattr(arr_types.get(c.rhs_array), "dtype", None)
        )[0]
        extra_bytes += max(
            0.0,
            iter_vol * float(lhs_sz + rhs_sz) / max(1.0, tile_reuse) - compulsory_bytes,
        )

    gather_read: dict[str, float] = {}
    scatter_write: dict[str, float] = {}
    for stmt in term.stmts:
        stmt_set = _fix_isl_set(
            stmt.domain, shape_map, defaulted, assumptions=assumptions
        )
        w_arr = stmt.assignee.array
        if w_arr in arr_types and any(
            _collect_subscripts_generic(ix) for ix in stmt.assignee.indices
        ):
            w_sz, _ = _dtype_itemsize_and_kind(arr_types[w_arr].dtype)
            rw_mult = (
                2.0 if getattr(stmt, "kind", "assign") in ("add", "accumulate") else 1.0
            )
            vol = float(_projected_access_elements(stmt_set, stmt.assignee.indices))
            scatter_write[w_arr] = scatter_write.get(
                w_arr, 0.0
            ) + rw_mult * vol * float(w_sz)

        reds = _collect_reductions_generic(stmt.expr)
        sites = (
            [
                (
                    _fix_isl_set(
                        r.domain, shape_map, defaulted, assumptions=assumptions
                    ),
                    r.body,
                )
                for r in reds
            ]
            if reds
            else [(stmt_set, stmt.expr)]
        )
        for dom_c, body in sites:
            for aname, idx_t in _collect_subscripts_generic(body):
                if aname in arr_types and any(
                    _collect_subscripts_generic(ix) for ix in idx_t
                ):
                    r_sz, _ = _dtype_itemsize_and_kind(arr_types[aname].dtype)
                    gather_read[aname] = gather_read.get(aname, 0.0) + float(
                        _projected_access_elements(dom_c, idx_t)
                    ) * float(r_sz)

    for bucket, comp in (
        (gather_read, read_bytes or {}),
        (scatter_write, write_bytes or {}),
    ):
        for aname, g_bytes in bucket.items():
            base_b = float(comp.get(aname, 0))
            if g_bytes > base_b:
                extra_bytes += g_bytes - base_b

    return max(compulsory_bytes, compulsory_bytes + extra_bytes)


def analyze_roofline(
    term_or_sched: Any,
    profile: HardwareProfile | str | Any | None = None,
    *,
    shapes: Mapping[str, int] | None = None,
    code: str | None = None,
    allow_mixed_precision: bool = False,
) -> RooflineReport:
    """Compute a 3-layer hardware-pipe roofline + Little's-Law report."""
    term, sched, target, kname = _unwrap_term_and_sched(term_or_sched)
    hw = resolve_hardware_profile(profile, target=target)

    shape_map: dict[str, int] = {}
    if sched is not None:
        for k, v in getattr(sched, "_sizes", {}).items():
            if isinstance(v, int | np.integer) and not isinstance(v, bool):
                shape_map[str(k)] = int(v)
    if shapes:
        shape_map.update({str(k): int(v) for k, v in shapes.items()})

    defaulted: set[str] = set()
    assumptions = getattr(sched, "_assumptions", None) if sched is not None else None

    flops, compulsory_bytes, _iter_vols, r_bytes, w_bytes = (
        _compute_algorithmic_metrics(
            term, shape_map, defaulted, assumptions=assumptions
        )
    )
    sched_info = _estimate_grid_and_barriers(
        term, sched, hw, shape_map, defaulted, code=code
    )
    cm = sched_info["cm"]
    if (
        flops <= 0.0
        and cm is not None
        and cm.estimated_flops_per_wg
        and cm.estimated_flops_per_wg > 0.0
    ):
        flops = float(cm.estimated_flops_per_wg) * float(
            max(1, int(sched_info["grid_workgroups"]))
        )

    alg_ai = flops / max(1.0, compulsory_bytes)
    contractions = _detect_contractions(term)
    emitted_pipe, emitted_peak, best_pipe, best_peak, pipe_warn = (
        _detect_emitted_and_best_pipe(
            term,
            sched,
            hw,
            contractions,
            target=target,
            code=code,
            allow_mixed_precision=allow_mixed_precision,
        )
    )

    def _pipe_roof(peak: float) -> tuple[float, float]:
        roof = min(peak, hw.peak_bw_gb_s * alg_ai) if flops > 0 else 0.0
        t_us = (
            flops / (roof * 1e3)
            if (flops > 0 and roof > 0)
            else compulsory_bytes / (hw.peak_bw_gb_s * 1e3)
        )
        return roof, t_us

    alg_peak_gflops, alg_min_time_us = _pipe_roof(best_peak)
    emitted_roof_gflops, emitted_time_us = _pipe_roof(emitted_peak)

    scheduled_bytes = _estimate_scheduled_global_bytes(
        term,
        compulsory_bytes,
        contractions,
        sched_info,
        shape_map,
        defaulted,
        read_bytes=r_bytes,
        write_bytes=w_bytes,
        assumptions=assumptions,
    )
    if hw.kind == "gpu":
        sm_util = min(
            1.0, float(max(1, int(sched_info["grid_workgroups"]))) / float(hw.num_sms)
        )
        occ_pct = sched_info["est_occ_pct"]
        occ_util = (
            max(0.05, min(1.0, float(occ_pct) / 50.0)) if occ_pct is not None else 0.5
        )
        eff_compute_gflops = emitted_peak * sm_util * occ_util
    else:
        eff_compute_gflops = emitted_peak
    compute_time_us = (
        flops / (max(1e-9, eff_compute_gflops) * 1e3) if flops > 0 else 0.0
    )

    ll = _compute_littles_law(
        hw, sched_info, scheduled_bytes=scheduled_bytes, compute_time_us=compute_time_us
    )
    eff_bw = max(
        1e-6, min(hw.peak_bw_gb_s * ll.coalescing_efficiency, ll.latency_limited_gb_s)
    )
    memory_time_us = scheduled_bytes / (eff_bw * 1e3)
    floor_us = ll.barrier_overhead_us + ll.launch_overhead_us
    est_time_us = max(compute_time_us, memory_time_us) + floor_us

    notes: list[str] = []
    if defaulted:
        notes.append(
            "Defaulted unbound symbolic parameter(s): "
            + ", ".join(f"{k}={shape_map[k]}" for k in sorted(defaulted))
            + ". Pass shapes={...} for exact problem dimensions."
        )
    warp_tail_waste_pct, wg_sz = (
        sched_info["warp_tail_waste_pct"],
        sched_info["wg_size"],
    )
    if (
        hw.kind == "gpu"
        and wg_sz is not None
        and wg_sz > hw.warp_size
        and warp_tail_waste_pct is not None
        and warp_tail_waste_pct >= 10.0
    ):
        sev = "HIGH" if warp_tail_waste_pct >= 25.0 else "MEDIUM"
        notes.append(
            f"[{sev}] WARP_TAIL_WASTE: work-group size {wg_sz} wastes "
            f"{warp_tail_waste_pct:.1f}% lanes on {hw.warp_size}-thread warps; "
            f"choose a multiple of {hw.warp_size}."
        )

    return RooflineReport(
        kernel_name=kname,
        target=target,
        profile=hw,
        resolved_shapes=dict(shape_map),
        algorithmic_min=AlgorithmicLayer(
            flops=flops,
            compulsory_bytes=compulsory_bytes,
            arithmetic_intensity=alg_ai,
            peak_gflops_best_pipe=alg_peak_gflops,
            min_time_us=alg_min_time_us,
        ),
        isa_pipe_ceiling=ISAPipeLayer(
            emitted_pipe=emitted_pipe,
            emitted_pipe_peak_gflops=emitted_peak,
            best_eligible_pipe=best_pipe,
            best_eligible_pipe_peak_gflops=best_peak,
            pipe_gap_ratio=best_peak / max(1e-9, emitted_peak),
            emitted_roofline_gflops=emitted_roof_gflops,
            emitted_time_us=emitted_time_us,
            warning=pipe_warn,
        ),
        scheduled_ceiling=ScheduledLayer(
            scheduled_global_bytes=scheduled_bytes,
            scheduled_arithmetic_intensity=flops / max(1.0, scheduled_bytes),
            coalescing_efficiency=ll.coalescing_efficiency,
            effective_bw_gb_s=eff_bw,
            compute_time_us=compute_time_us,
            memory_time_us=memory_time_us,
            barrier_launch_floor_us=floor_us,
            estimated_time_us=est_time_us,
            achievable_gflops=flops / (est_time_us * 1e3)
            if (flops > 0 and est_time_us > 0)
            else 0.0,
            roofline_fraction=min(1.0, alg_min_time_us / est_time_us)
            if est_time_us > 0
            else 0.0,
            emitted_roofline_fraction=min(1.0, emitted_time_us / est_time_us)
            if est_time_us > 0
            else 0.0,
            bottleneck=ll.regime,
        ),
        littles_law=ll,
        defaulted_shapes=tuple(sorted(defaulted)),
        notes=tuple(notes),
        warp_tail_waste_pct=warp_tail_waste_pct,
    )
