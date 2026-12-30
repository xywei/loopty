"""Polyhedral transformation-opportunity discovery (``suggest_optimizations``)."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import numpy as np

from loopty.backends.cuda.arch import resolve_cuda_arch
from loopty.perf.roofline.analysis import (
    _access_footprint_elements,
    _array_shape_elements,
    _unwrap_term_and_sched,
    analyze_roofline,
)
from loopty.perf.roofline.ast_isl import (
    _collect_reductions_generic,
    _collect_subscripts_generic,
    _dtype_itemsize_and_kind,
    _eval_dim_with_defaults,
    _eval_symbolic_int,
    _expr_vars_generic,
    _fix_isl_set,
    _isl_dim_extents,
    _isl_set_cardinality,
)
from loopty.perf.roofline.pipes import (
    _detect_contractions,
    _handle_axis_name,
    _schedule_step_names_and_kwargs,
    _temp_enclosing_inames,
)
from loopty.perf.roofline.profiles import (
    HardwareProfile,
    resolve_hardware_profile,
)
from loopty.perf.roofline.types import (
    OptimizationOpportunity,
)


def _suggest_pipeline_fusion(
    pipeline: Any, profile: HardwareProfile, shapes: Mapping[str, int] | None
) -> list[OptimizationOpportunity]:
    """Detect high intermediate HBM/DRAM traffic across Pipeline stages."""
    shape_map: dict[str, int] = dict(getattr(pipeline, "size_hints", {}) or {})
    if shapes:
        shape_map.update({str(k): int(v) for k, v in shapes.items()})
    defaulted: set[str] = set()

    buf_shapes: Mapping[str, tuple[Any, ...]] = getattr(pipeline, "_buffer_shapes", {})
    buf_dtypes: Mapping[str, Any] = getattr(pipeline, "_buffer_dtypes", {})
    buf_is_scalar: Mapping[str, bool] = getattr(pipeline, "_buffer_is_scalar", {})
    inputs = set(getattr(pipeline, "inputs", ()))
    outputs = set(getattr(pipeline, "outputs", ()))
    scratch = set(getattr(pipeline, "scratch_buffers", ()))

    def _buf_nbytes(name: str) -> float:
        shape = () if buf_is_scalar.get(name, False) else buf_shapes.get(name, ())
        if not shape:
            return 0.0
        elems = math.prod(
            _eval_dim_with_defaults(d, shape_map, defaulted) for d in shape
        )
        return float(elems * _dtype_itemsize_and_kind(buf_dtypes.get(name))[0])

    write_counts: dict[str, int] = {}
    read_counts: dict[str, int] = {}
    flat_stages = getattr(pipeline, "_flat_stages", ())
    for flat in flat_stages:
        mult = math.prod(
            max(1, int(_eval_symbolic_int(lp_node.count, shape_map) or 1))
            for lp_node in getattr(flat, "loop_stack", ())
        )
        for b in getattr(flat, "written_buffers", ()):
            if not buf_is_scalar.get(b, False):
                write_counts[b] = write_counts.get(b, 0) + mult
        for b in getattr(flat, "read_buffers", ()):
            if not buf_is_scalar.get(b, False):
                read_counts[b] = read_counts.get(b, 0) + mult

    intermediates = {
        b
        for b in ((scratch | (set(write_counts) & set(read_counts))) - inputs)
        if write_counts.get(b, 0) > 0 and read_counts.get(b, 0) > 0
    }
    io_bytes = sum(
        _buf_nbytes(b) for b in (inputs | outputs) if not buf_is_scalar.get(b, False)
    )
    offenders = [
        (b, rw)
        for b in sorted(intermediates)
        if (
            rw := float(write_counts.get(b, 0) + read_counts.get(b, 0)) * _buf_nbytes(b)
        )
        > 0
    ]
    inter_traffic = sum(rw for _, rw in offenders)
    if not (
        offenders
        and (
            inter_traffic > io_bytes
            or (io_bytes > 0 and inter_traffic >= 0.5 * io_bytes)
        )
    ):
        return []

    def _fmt_rw(rw: float) -> str:
        return f"{rw / (1 << 20):.2f} MB" if rw >= (1 << 20) else f"{rw / 1024:.1f} KiB"

    top_names = ", ".join(
        f"{b} ({_fmt_rw(rw)})" for b, rw in sorted(offenders, key=lambda x: -x[1])[:4]
    )
    return [
        OptimizationOpportunity(
            "kernel_fusion",
            f"Fuse {len(flat_stages)}-stage pipeline to eliminate intermediate traffic",
            round(max(1.2, (io_bytes + inter_traffic) / max(1.0, io_bytes)), 2),
            f"Intermediate buffer round-trips ({inter_traffic:,.0f} B across "
            f"{top_names}) exceed compulsory I/O ({io_bytes:,.0f} B) by "
            f"{inter_traffic / max(1.0, io_bytes):.2f}x on {profile.name}.",
            "fuse_kernels(stage_a, stage_b)  # or Schedule.tile_waterfall(...)",
            1,
            {
                "intermediate_bytes": inter_traffic,
                "io_bytes": io_bytes,
                "buffers": [b for b, _ in offenders],
            },
        )
    ]


def _accepted_mma_tile(
    given: Any, output: str, is_f64: bool, hw: HardwareProfile, sizes: Mapping[str, int]
) -> str | None:
    """The ``mma_tile`` call that this kernel takes at ``sizes``, or ``None``.

    The step itself is asked, so what it refuses is not advised.
    """
    from loopty.schedule import IllegalCast, Schedule, UnbuildableSchedule

    kernel = given.source if isinstance(given, Schedule) else given
    handle = getattr(kernel, output, None)
    if handle is None:
        return None
    if isinstance(given, Schedule) and given.target == "cuda":
        target = given._raw_target
        starts = [("sched", given), (f"Schedule(kernel, target={target!r})", None)]
    else:
        # A name of its own: "cuda" alone would look for a device here.
        arch = hw.cuda_arch or "sm_80"
        target = f"cuda:{resolve_cuda_arch(arch).arch}"
        starts = [(f"Schedule(kernel, target={target!r})", None)]
    m, n, k = (8, 8, 4) if is_f64 else (16, 16, 16)
    options: dict[str, Any] = {"m": m, "n": n, "k": k}
    shown = f"m={m}, n={n}, k={k}"
    if is_f64:
        options["dtype"] = np.float64
        shown += ", dtype=np.float64"
    for text, sched in starts:
        for trans_b in (False, True):
            try:
                tried = sched or Schedule(kernel, target=target)
                said = text
                for name, value in sizes.items():
                    size = getattr(kernel, name, None)
                    if size is not None and value % m == 0:
                        tried = tried.assume(size % m == 0)
                        said += f".assume(kernel.{name} % {m} == 0)"
                tried.mma_tile(handle, trans_b=trans_b, **options)
            except (IllegalCast, UnbuildableSchedule, ValueError):
                continue
            also = ", trans_b=True" if trans_b else ""
            return f"{said}.mma_tile(kernel.{output}, {shown}{also})"
    return None


def suggest_optimizations(
    term_or_sched_or_pipeline: Any,
    profile: HardwareProfile | str | Any = "hopper_gpu",
    *,
    shapes: Mapping[str, int] | None = None,
    allow_mixed_precision: bool = False,
) -> list[OptimizationOpportunity]:
    """Discover polyhedral and hardware-pipe optimization opportunities from IR/ISL."""
    from loopty.ir.term import ArrType
    from loopty.pipeline.arena import Pipeline

    if getattr(term_or_sched_or_pipeline, "_pipeline", None) is not None:
        term_or_sched_or_pipeline = term_or_sched_or_pipeline._pipeline
    if isinstance(term_or_sched_or_pipeline, Pipeline):
        hw = resolve_hardware_profile(profile, target="c")
        opps = _suggest_pipeline_fusion(term_or_sched_or_pipeline, hw, shapes)
        seen_terms: set[int] = set()
        merged_shapes = {
            **dict(getattr(term_or_sched_or_pipeline, "size_hints", {}) or {}),
            **({str(k): int(v) for k, v in shapes.items()} if shapes else {}),
        }
        for flat in getattr(term_or_sched_or_pipeline, "_flat_stages", ()):
            st_obj = flat.stage.schedule
            if id(st_obj) in seen_terms:
                continue
            seen_terms.add(id(st_obj))
            try:
                st_label = flat.stage.name or flat.term.name
                for o in suggest_optimizations(
                    st_obj,
                    hw,
                    shapes=merged_shapes,
                    allow_mixed_precision=allow_mixed_precision,
                ):
                    if o.kind != "kernel_fusion":
                        opps.append(
                            replace(
                                o,
                                title=f"[{st_label}] {o.title}",
                                priority=o.priority + 1,
                                metadata=dict(o.metadata),
                            )
                        )
            except Exception:  # noqa: BLE001
                continue
        opps.sort(key=lambda o: (o.priority, -o.estimated_speedup))
        return opps

    term, sched, target, _kname = _unwrap_term_and_sched(term_or_sched_or_pipeline)
    hw = resolve_hardware_profile(profile, target=target)
    report = analyze_roofline(
        term_or_sched_or_pipeline,
        hw,
        shapes=shapes,
        allow_mixed_precision=allow_mixed_precision,
    )
    shape_map, defaulted = dict(report.resolved_shapes), set(report.defaulted_shapes)
    assumptions = getattr(sched, "_assumptions", None) if sched is not None else None
    steps = _schedule_step_names_and_kwargs(sched) if sched is not None else []
    arr_types = {name: typ for name, typ in term.params if isinstance(typ, ArrType)}
    temp_enclosing = _temp_enclosing_inames(term, arr_types)
    opps: list[OptimizationOpportunity] = []
    contractions = _detect_contractions(term)

    # 1. Contraction -> MMA / 2D-local / dot_isa
    isa_c = report.isa_pipe_ceiling
    if contractions and isa_c.pipe_gap_ratio >= (
        1.5 if isa_c.best_eligible_pipe == "tensor_fp64" else 2.0
    ):
        c0, gap = contractions[0], isa_c.pipe_gap_ratio
        meta: dict[str, Any] = {
            "stmt_id": c0.stmt_id,
            "pipe_gap": gap,
            "best_pipe": isa_c.best_eligible_pipe,
        }
        tile = None
        if c0.is_widening_int:
            isa_hint = (
                "wasm_relaxed_simd"
                if "wasm_relaxed_simd" in (hw.name, hw.cost_model_device)
                else ("cuda_dp4a" if hw.kind == "gpu" else "x86_avx2")
            )
            k_ax = c0.reduction_axes[0] if c0.reduction_axes else "k"
            opps.append(
                OptimizationOpportunity(
                    "contraction_pipe",
                    f"Lower integer dot contraction ({c0.out_array}) onto "
                    f"{isa_hint} widening dot ISA",
                    round(gap, 1),
                    f"Contraction {c0.out_array} += {c0.lhs_array} * {c0.rhs_array} "
                    f"runs on '{isa_c.emitted_pipe}', leaving ~{gap:.1f}x widening "
                    f"dot throughput unused on {hw.name}.",
                    f"sched.vectorize(kernel.{k_ax}, pattern={isa_hint!r})",
                    1,
                    meta,
                )
            )
        elif (
            c0.is_2d_matmul
            and hw.supports_tensor_core
            and isa_c.best_eligible_pipe in ("tensor_fp64", "tensor_fp16")
        ):
            tile = _accepted_mma_tile(
                sched or term_or_sched_or_pipeline, c0.out_array,
                isa_c.best_eligible_pipe == "tensor_fp64", hw, shape_map,
            )
        if tile is not None:
            is_f64 = isa_c.best_eligible_pipe == "tensor_fp64"
            em_tf = isa_c.emitted_pipe_peak_gflops / 1e3
            best_tf = isa_c.best_eligible_pipe_peak_gflops / 1e3
            tc_label = "FP64 DMMA" if is_f64 else "Tensor Core"
            sched_raw_target = (
                getattr(sched, "_raw_target", "") if sched is not None else ""
            )
            eff_arch = (
                sched_raw_target.split(":", 1)[1]
                if isinstance(sched_raw_target, str)
                and sched_raw_target.startswith("cuda:")
                else hw.cuda_arch
            )
            if eff_arch:
                arch_spec = resolve_cuda_arch(eff_arch)
                meta["cuda_arch"] = arch_spec.arch
                meta["cuda_family"] = arch_spec.family
                meta["tensor_core_families"] = arch_spec.tensor_core_families
                if is_f64:
                    meta["recommended_tc_isa"] = "dmma"
                elif arch_spec.supports("tcgen05"):
                    tc_label = "Blackwell tcgen05/TMEM Tensor Core"
                    meta["recommended_tc_isa"] = "tcgen05"
                elif arch_spec.supports("wgmma"):
                    tc_label = "Hopper wgmma Tensor Core"
                    meta["recommended_tc_isa"] = "wgmma"
                elif arch_spec.supports("mma_sync"):
                    tc_label = "mma_sync Tensor Core"
                    meta["recommended_tc_isa"] = "mma_sync"
                else:
                    meta["recommended_tc_isa"] = "wmma"
            opps.append(
                OptimizationOpportunity(
                    "contraction_pipe",
                    (
                        f"Map FP64 contraction ({c0.out_array}) onto FP64 DMMA "
                        "Tensor Cores (8x8x4)"
                        if is_f64
                        else f"Map contraction ({c0.out_array}) onto Tensor Cores "
                        "(mma_tile) or 2D local tiling"
                    ),
                    round(gap, 1),
                    f"2D {'FP64 ' if is_f64 else ''}contraction {c0.out_array} += "
                    f"{c0.lhs_array} * {c0.rhs_array} runs on "
                    f"'{isa_c.emitted_pipe}' ({em_tf:.1f} TFLOP/s) vs "
                    f"{tc_label} peak "
                    f"({best_tf:.1f} TFLOP/s, ~{gap:.1f}x headroom).",
                    tile,
                    1,
                    meta,
                )
            )
        elif not c0.is_widening_int and isa_c.best_eligible_pipe not in (
            "scalar_fp32", "scalar_fp64", "tensor_fp64", "tensor_fp16",
        ):
            ax = (
                c0.output_axes[-1]
                if c0.output_axes
                else (c0.reduction_axes[0] if c0.reduction_axes else "j")
            )
            opps.append(
                OptimizationOpportunity(
                    "contraction_pipe",
                    f"Vectorize / register-tile contraction ({c0.out_array}) onto "
                    f"{isa_c.best_eligible_pipe}",
                    round(gap, 1),
                    f"Contraction {c0.out_array} runs on scalar pipe "
                    f"'{isa_c.emitted_pipe}', leaving ~{gap:.1f}x SIMD pipe "
                    f"throughput unused on {hw.name}.",
                    f"sched.tile_waterfall(kernel.{ax}, widths=(8, 4, 1)) "
                    f"# or sched.vectorize(kernel.{ax})",
                    1,
                    meta,
                )
            )

    # 2. Low Grid Parallelism -> Split-K (reduction axes ONLY)
    if hw.kind == "gpu" and report.littles_law.grid_workgroups < 2 * hw.num_sms:
        grid_wgs = report.littles_law.grid_workgroups
        output_parallel_axes: set[str] = (
            set().union(*temp_enclosing.values()) if temp_enclosing else set()
        )
        for st in term.stmts:
            if st.assignee.array in arr_types:
                for ix in st.assignee.indices:
                    output_parallel_axes |= _expr_vars_generic(ix)
        if sched is not None and getattr(sched, "buildable", (False, ""))[0]:
            try:
                from loopy.kernel.data import GroupInameTag, LocalInameTag

                for nm, ino in sched.kernel.default_entrypoint.inames.items():
                    if any(
                        isinstance(t, GroupInameTag | LocalInameTag) for t in ino.tags
                    ):
                        output_parallel_axes.add(nm)
                        base_nm = re.sub(r"(?:_\d+)?_(?:outer|inner)$", "", nm)
                        if base_nm:
                            output_parallel_axes.add(base_nm)
            except Exception:  # noqa: BLE001
                pass

        best_red: tuple[str, int] | None = None
        for stmt in term.stmts:
            out_vars = (
                set().union(*(_expr_vars_generic(ix) for ix in stmt.assignee.indices))
                if stmt.assignee.indices
                else set()
            )
            for red in _collect_reductions_generic(stmt.expr):
                exts = _isl_dim_extents(
                    _fix_isl_set(
                        red.domain, shape_map, defaulted, assumptions=assumptions
                    )
                )
                for rax in red.inames:
                    if rax not in output_parallel_axes and (
                        best_red is None or exts.get(rax, 0) > best_red[1]
                    ):
                        best_red = (rax, exts.get(rax, 0))
            if getattr(stmt, "kind", "assign") in ("add", "accumulate"):
                w_arr = stmt.assignee.array
                non_red = (
                    out_vars
                    | output_parallel_axes
                    | (
                        temp_enclosing.get(w_arr, set())
                        if w_arr not in arr_types
                        else set()
                    )
                )
                exts = _isl_dim_extents(
                    _fix_isl_set(
                        stmt.domain, shape_map, defaulted, assumptions=assumptions
                    )
                )
                for ax in stmt.inames:
                    if ax not in non_red and (
                        best_red is None or exts.get(ax, 0) > best_red[1]
                    ):
                        best_red = (ax, exts.get(ax, 0))

        if best_red is not None and best_red[1] >= (
            64 if grid_wgs < hw.num_sms else 256
        ):
            rax, k_ext = best_red
            needed = max(2, math.ceil((2 * hw.num_sms) / max(1, grid_wgs)))
            max_splits = max(2, k_ext // 32)
            splits = min(
                1 << max(1, (min(needed, max_splits) - 1).bit_length()), max_splits
            )
            est_speedup = max(
                1.3,
                min(float(hw.num_sms) / max(1.0, float(grid_wgs)), float(splits))
                * 0.85,
            )
            ll_u = 100.0 * report.littles_law.littles_law_utilization
            opps.append(
                OptimizationOpportunity(
                    "split_k",
                    f"Apply Split-K along reduction axis '{rax}' (extent={k_ext}) "
                    f"to saturate {hw.num_sms} SMs",
                    round(est_speedup, 1),
                    f"Current grid launches only {grid_wgs} work-group(s) (< 2x "
                    f"{hw.num_sms} SMs on {hw.name}, Little's-Law BW utilization "
                    f"{ll_u:.1f}%), while reduction axis '{rax}' has extent {k_ext}.",
                    f"launch_plan(sched.split_reduce(kernel.{rax}, {splits})) "
                    f"# Split-K into {splits} partial WGs",
                    1 if grid_wgs < hw.num_sms else 2,
                    {
                        "axis": rax,
                        "extent": k_ext,
                        "grid_workgroups": grid_wgs,
                        "recommended_splits": splits,
                    },
                )
            )

    # 3. High Intermediate HBM Traffic in multi-statement Term
    if len(term.stmts) >= 2:
        stmt_w: dict[str, set[str]] = {}
        stmt_r: dict[str, set[str]] = {}
        for st in term.stmts:
            if st.assignee.array in arr_types:
                stmt_w.setdefault(st.assignee.array, set()).add(st.id)
            for aname, _ in _collect_subscripts_generic(st.expr):
                if aname in arr_types:
                    stmt_r.setdefault(aname, set()).add(st.id)
        intermediates = [
            a
            for a in arr_types
            if a in stmt_w
            and a in stmt_r
            and (stmt_w[a] != stmt_r[a] or len(stmt_w[a] | stmt_r[a]) > 1)
        ]
        if intermediates:
            arr_b = {
                a: float(
                    _array_shape_elements(arr_types[a], shape_map, defaulted)
                    * _dtype_itemsize_and_kind(arr_types[a].dtype)[0]
                )
                for a in arr_types
            }
            inter_rw = sum(2.0 * arr_b[a] for a in intermediates)
            ext_io = sum(arr_b[a] for a in arr_types if a not in intermediates)
            if inter_rw > ext_io and inter_rw > 0:
                inter_list = ", ".join(intermediates)
                opps.append(
                    OptimizationOpportunity(
                        "kernel_fusion",
                        f"Stage/fuse intermediate array(s) {inter_list} out of "
                        "global memory",
                        round(max(1.2, (ext_io + inter_rw) / max(1.0, ext_io)), 2),
                        f"Global read+write traffic on intermediate array(s) "
                        f"{inter_list} ({inter_rw:,.0f} B) exceeds external I/O "
                        f"({ext_io:,.0f} B).",
                        "fuse_kernels(...)  # or scratch(..., memory='local')",
                        2,
                        {
                            "intermediate_bytes": inter_rw,
                            "io_bytes": ext_io,
                            "buffers": intermediates,
                        },
                    )
                )

    # 4. ISL Reuse-Volume Tiling
    already_tiled: set[str] = set()
    for m, a, _kw in steps:
        if m in ("split", "tile", "mma_tile", "tile_waterfall"):
            for arg in a[:2]:
                already_tiled.add(_handle_axis_name(arg))
        if m in ("mma_tile", "tile_waterfall"):
            already_tiled.add("__all__")

    if "__all__" not in already_tiled:
        indirect_arrays = {
            sub_arr
            for st in term.stmts
            for ix in (
                *st.assignee.indices,
                *(
                    i
                    for _, idx_t in _collect_subscripts_generic(st.expr)
                    for i in idx_t
                ),
            )
            for sub_arr, _ in _collect_subscripts_generic(ix)
        }
        best_reuse: tuple[float, str, str, int, int] | None = None
        for stmt in term.stmts:
            reds = _collect_reductions_generic(stmt.expr)
            cset = _fix_isl_set(
                reds[0].domain if reds else stmt.domain,
                shape_map,
                defaulted,
                assumptions=assumptions,
            )
            iter_vol = _isl_set_cardinality(cset)
            if iter_vol <= 0:
                continue
            extents = _isl_dim_extents(cset)
            for aname, idx_t in _collect_subscripts_generic(
                reds[0].body if reds else stmt.expr
            ):
                if aname not in arr_types or aname in indirect_arrays:
                    continue
                atyp = arr_types[aname]
                dt_sz, dt_kind = _dtype_itemsize_and_kind(atyp.dtype)
                if dt_kind == "b" or (dt_kind in ("i", "u") and dt_sz >= 4):
                    continue
                if defaulted and any(
                    _expr_vars_generic(ax_e) & defaulted
                    for ax_e in (getattr(atyp, "axes", ()) or ())
                ):
                    continue
                arr_elems = _array_shape_elements(atyp, shape_map, defaulted)
                if arr_elems * dt_sz < 4096:
                    continue
                reuse_ratio = float(iter_vol) / max(
                    1.0, float(_access_footprint_elements(cset, idx_t, arr_elems))
                )
                if reuse_ratio < 4.0:
                    continue
                idx_vars = (
                    set().union(*(_expr_vars_generic(ix) for ix in idx_t))
                    if idx_t
                    else set()
                )
                for ax, ext in extents.items():
                    if ax in idx_vars or ax in already_tiled or ext <= 16:
                        continue
                    tile_sz = (
                        64
                        if (hw.kind == "gpu" and ext > 64)
                        else (32 if ext > 32 else 16)
                    )
                    if tile_sz < ext and (
                        best_reuse is None or reuse_ratio > best_reuse[0]
                    ):
                        best_reuse = (reuse_ratio, ax, aname, tile_sz, ext)

        if best_reuse is not None:
            reuse_ratio, ax, aname, tile_sz, ext = best_reuse
            cache_loc = "__local/registers" if hw.kind == "gpu" else "L1/registers"
            opps.append(
                OptimizationOpportunity(
                    "reuse_tiling",
                    f"Tile high-reuse axis '{ax}' (extent={ext}, tile={tile_sz}) "
                    f"to cache '{aname}'",
                    round(
                        max(
                            1.5, min(16.0, min(float(tile_sz), math.sqrt(reuse_ratio)))
                        ),
                        1,
                    ),
                    f"ISL iteration-to-data volume ratio for '{aname}' is "
                    f"{reuse_ratio:.1f}x along untiled invariant axis '{ax}' "
                    f"(extent={ext}); tiling caches '{aname}' in {cache_loc}.",
                    f"sched.split(kernel.{ax}, {tile_sz})",
                    2,
                    {
                        "axis": ax,
                        "array": aname,
                        "tile_size": tile_sz,
                        "reuse_ratio": reuse_ratio,
                    },
                )
            )

    opps.sort(key=lambda o: (o.priority, -o.estimated_speedup))
    return opps
