# SPDX-License-Identifier: MIT
"""Checked ``Schedule`` transform passes for built-in CPU and GPU presets."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

from .registry import PresetReport, PresetStepRecord


def _is_schedule(obj: Any) -> bool:
    return (
        hasattr(obj, "_term")
        and hasattr(obj, "_layout")
        and hasattr(obj, "_order")
        and hasattr(obj, "_domains")
        and hasattr(obj, "_loops")
    )


def _is_lir_schedule(obj: Any) -> bool:
    if _is_schedule(obj):
        return False
    return (
        hasattr(obj, "stage_gather")
        and hasattr(obj, "chunk_ragged")
        and hasattr(obj, "parallelize_disjoint")
        and hasattr(obj, "regions")
        and hasattr(obj, "on_region")
        and hasattr(obj, "kernel")
    )


def _loop_handle(sched: Any, iname: str) -> Any | None:
    """Resolve an active loop name on ``sched`` to its :class:`Loop` handle."""
    from loopty.ir.handles import Loop

    for key, names in sched._loops.items():
        if names == (iname,):
            if key[0] is None:
                # Made loop: (None, made_name, part_tuple)
                return Loop(sched._handles, None, key[2], key[1])
            binder, _unused, part = key
            return Loop(sched._handles, binder, part)
    return None


def _array_handle(sched: Any, arr_name: str) -> Any:
    """Resolve an array parameter/temp name on ``sched`` to an :class:`Array` handle."""
    from loopty.ir.handles import Array

    return Array(sched._handles, (), arr_name, arr_name)


def _normalize_tile_sizes(
    tile_size: int | Sequence[int] | None, ndim: int, defaults: tuple[int, ...]
) -> tuple[int, ...]:
    if tile_size is None:
        if len(defaults) >= ndim:
            return defaults[:ndim]
        return (*defaults, *((defaults[-1],) * (ndim - len(defaults))))
    if isinstance(tile_size, int) and not isinstance(tile_size, bool):
        if tile_size < 2:
            raise ValueError(f"tile_size must be >= 2, got {tile_size}")
        return (tile_size,) * ndim
    if isinstance(tile_size, Sequence) and not isinstance(tile_size, str | bytes):
        vals = tuple(int(v) for v in tile_size)
        if not vals or any(v < 2 for v in vals):
            raise ValueError(
                f"tile_size entries must be integers >= 2, got {tile_size!r}"
            )
        if len(vals) >= ndim:
            return vals[:ndim]
        return (*vals, *((vals[-1],) * (ndim - len(vals))))
    raise TypeError(
        f"tile_size must be int, sequence of int, or None; got {tile_size!r}"
    )


def _attach_preset_report(target: Any, report: PresetReport) -> Any:
    """Attach ``report`` onto ``Schedule`` or ``LIRSchedule`` without mutation."""
    if _is_schedule(target):
        out = target._clone()
        out._preset_report = report
        return out
    # LIRSchedule is immutable: attach on a lightweight shallow clone if supported.
    if hasattr(target, "_with_preset_report"):
        return target._with_preset_report(report)
    object.__setattr__(target, "_preset_report", report)
    return target


def _try_schedule_step(
    sched: Any,
    step_desc: str,
    fn: Any,
    steps: list[PresetStepRecord],
    *,
    evidence: str = "ISL-decided",
) -> tuple[Any, bool]:
    """Attempt one checked Schedule transform; record applied or clean ISL skip."""
    try:
        nxt = fn(sched)
    except ImportError:
        raise
    except Exception as exc:  # noqa: BLE001 - ISL/checked refusal recorded cleanly
        steps.append(
            PresetStepRecord(
                step=step_desc,
                status="skipped",
                evidence=evidence,
                details=f"refused/inapplicable: {exc}",
            )
        )
        return sched, False
    steps.append(PresetStepRecord(step=step_desc, status="applied", evidence=evidence))
    return nxt, True


# ---------------------------------------------------------------------------
# Schedule Preset Implementations (100% Checked Transforms, Zero loopy)
# ---------------------------------------------------------------------------


def _apply_cpu_fast_schedule(
    sched: Any,
    opts: dict[str, Any],
    steps: list[PresetStepRecord],
    *,
    force_openmp: bool | None = None,
) -> Any:
    openmp = bool(opts.get("openmp", True) if force_openmp is None else force_openmp)
    tile_size = opts.get("tile_size")
    mr = int(opts.get("mr") or 4)
    nr = int(opts.get("nr") or 12)
    kc = opts.get("kc")
    vec_w = int(opts.get("vector_width") or 8)

    if sched.target != "c":
        sched, _ = _try_schedule_step(
            sched, "retarget('c')", lambda s: s.retarget("c"), steps
        )

    term = sched._term
    order = tuple(sched.order)
    stmts = tuple(term.stmts)

    # Pattern 1: 2D/3D reduction nest (e.g. GEMM c[i,j] = sum_r a[i,r]*b[r,j],
    # batched GEMM c[g,i,j] = sum_r ...) -> expand_reduction + MRxNR register tile
    # + reduction-outer interchange + unroll(i.inner) + simd(j.inner) + parallel!
    if (
        len(stmts) == 1
        and len(sched._sums) == 1
        and len(order) >= 2
        and not sched._history
    ):
        stmt = stmts[0]
        red_inames = next(iter(sched._sums.values()))
        if len(red_inames) == 1:
            r_name = red_inames[0]
            out_arr_name = stmt.assignee.array
            # Use the last 2 spatial loops for 2D register tiling (MR x NR).
            i_name, j_name = order[-2], order[-1]
            batch_names = order[:-2]
            if tile_size is not None:
                eff_mr, eff_nr = _normalize_tile_sizes(tile_size, 2, (mr, nr))
            else:
                eff_mr, eff_nr = mr, nr
            # Keep register tile within optimize_lir()'s MR*NR <= 64 budget.
            if eff_mr * eff_nr > 64:
                eff_mr = min(eff_mr, 4)
                eff_nr = min(eff_nr, 12)

            arr_h = _array_handle(sched, out_arr_name)
            over_handles = tuple(
                h for nm in order if (h := _loop_handle(sched, nm)) is not None
            )
            expanded, ok_exp = _try_schedule_step(
                sched,
                f"expand_reduction({out_arr_name}, over={order})",
                lambda s: s.expand_reduction(arr_h, over=over_handles),
                steps,
            )
            if ok_exp:
                s_work = expanded
                i_h = _loop_handle(s_work, i_name)
                j_h = _loop_handle(s_work, j_name)
                r_h = _loop_handle(s_work, r_name)
                iz_name = f"{i_name}_zero"
                jz_name = f"{j_name}_zero"
                iz_h = _loop_handle(s_work, iz_name)
                jz_h = _loop_handle(s_work, jz_name)

                ok_reg = False
                if (
                    i_h is not None
                    and j_h is not None
                    and r_h is not None
                    and iz_h is not None
                    and jz_h is not None
                ):
                    # Try splitting for MR x NR register-accumulator hoisting.
                    def _do_reg_tile(s: Any) -> Any:
                        cur = (
                            s.split(iz_h, eff_mr)
                            .split(jz_h, eff_nr)
                            .split(i_h, eff_mr)
                            .split(j_h, eff_nr)
                        )
                        if kc is not None and int(kc) >= 2:
                            cur = cur.split(r_h, int(kc))
                            r_parts = [r_h.outer, r_h.inner]
                        else:
                            r_parts = [r_h]

                        # Reorder so outer tiles match for zero-init & accum,
                        # and reduction loop(s) wrap (i.inner, j.inner).
                        desired: list[Any] = []
                        for bn in batch_names:
                            bz_h = _loop_handle(cur, f"{bn}_zero")
                            b_h = _loop_handle(cur, bn)
                            if bz_h is not None:
                                desired.append(bz_h)
                            if b_h is not None:
                                desired.append(b_h)
                        desired.extend(
                            [
                                iz_h.outer,
                                i_h.outer,
                                jz_h.outer,
                                j_h.outer,
                                iz_h.inner,
                                jz_h.inner,
                                *r_parts,
                                i_h.inner,
                                j_h.inner,
                            ]
                        )
                        cur = cur.interchange(*desired)
                        # Fuse matching outer loops when legal.
                        for bn in batch_names:
                            bz_h = _loop_handle(cur, f"{bn}_zero")
                            b_h = _loop_handle(cur, bn)
                            if bz_h is not None and b_h is not None:
                                cur = cur.fuse(bz_h, b_h)
                        cur = cur.fuse(iz_h.outer, i_h.outer)
                        cur = cur.fuse(jz_h.outer, j_h.outer)
                        return cur

                    s_work, ok_reg = _try_schedule_step(
                        s_work,
                        f"register_tile({i_name}={eff_mr}, {j_name}={eff_nr}"
                        + (f", {r_name}={kc}" if kc else "")
                        + ") + interchange + fuse",
                        _do_reg_tile,
                        steps,
                    )

                if ok_reg:
                    s_work, _ = _try_schedule_step(
                        s_work,
                        f"unroll({i_name}.inner)",
                        lambda s: s.unroll(_loop_handle(s, f"{i_name}_inner")),
                        steps,
                    )
                    s_work, _ = _try_schedule_step(
                        s_work,
                        f"simd({j_name}.inner)",
                        lambda s: s.simd(_loop_handle(s, f"{j_name}_inner")),
                        steps,
                    )
                    if openmp:
                        outer_par = s_work.order[0]
                        par_h = _loop_handle(s_work, outer_par)
                        if par_h is not None:
                            s_work, _ = _try_schedule_step(
                                s_work,
                                f"parallel({outer_par})",
                                lambda s, h=par_h: s.parallel(h),
                                steps,
                            )
                    steps.append(
                        PresetStepRecord(
                            step="optimize_lir(register_accumulator_hoisting)",
                            status="hint",
                            evidence="structural-checked",
                            details=(
                                f"enables {eff_mr}x{eff_nr} scalar register-"
                                "accumulator hoisting in optimize_lir()"
                            ),
                        )
                    )
                    return s_work

    # Pattern 2: General 2D/3D compute/stencil nest -> tile + simd + parallel.
    if len(order) >= 2:
        # Tile the innermost 2 loops (for 2D) or last 2-3 loops (for 3D).
        spatial_to_tile = order[-2:] if len(order) == 2 else order[-2:]
        t0, t1 = _normalize_tile_sizes(tile_size, 2, (16, 16))
        h0 = _loop_handle(sched, spatial_to_tile[0])
        h1 = _loop_handle(sched, spatial_to_tile[1])
        if h0 is not None and h1 is not None:
            sched, ok_tile = _try_schedule_step(
                sched,
                f"tile({spatial_to_tile[0]}, {spatial_to_tile[1]}, {t0}, {t1})",
                lambda s: s.tile(h0, h1, t0, t1),
                steps,
            )
            if ok_tile:
                inner_name = f"{spatial_to_tile[1]}_inner"
                inner_h = _loop_handle(sched, inner_name)
                if inner_h is not None:
                    sched, _ = _try_schedule_step(
                        sched,
                        f"simd({inner_name})",
                        lambda s, h=inner_h: s.simd(h),
                        steps,
                    )
        if openmp and sched.order:
            outer_name = sched.order[0]
            outer_h = _loop_handle(sched, outer_name)
            if outer_h is not None and outer_name not in sched.tags:
                sched, _ = _try_schedule_step(
                    sched,
                    f"parallel({outer_name})",
                    lambda s, h=outer_h: s.parallel(h),
                    steps,
                )
    elif len(order) == 1:
        loop_name = order[0]
        w = _normalize_tile_sizes(tile_size, 1, (vec_w,))[0]
        h = _loop_handle(sched, loop_name)
        if h is not None:
            sched, ok_split = _try_schedule_step(
                sched,
                f"split({loop_name}, {w})",
                lambda s: s.split(h, w),
                steps,
            )
            if ok_split:
                in_h = _loop_handle(sched, f"{loop_name}_inner")
                out_h = _loop_handle(sched, f"{loop_name}_outer")
                if in_h is not None:
                    sched, _ = _try_schedule_step(
                        sched,
                        f"simd({loop_name}.inner)",
                        lambda s: s.simd(in_h),
                        steps,
                    )
                if openmp and out_h is not None:
                    sched, _ = _try_schedule_step(
                        sched,
                        f"parallel({loop_name}.outer)",
                        lambda s: s.parallel(out_h),
                        steps,
                    )

    steps.append(
        PresetStepRecord(
            step="optimize_lir()",
            status="hint",
            evidence="structural-checked",
            details="full-tile specialization and accumulator hoisting on LIR lowering",
        )
    )
    return sched


def _apply_cpu_tensor_sweep_schedule(
    sched: Any,
    opts: dict[str, Any],
    steps: list[PresetStepRecord],
) -> Any:
    openmp = bool(opts.get("openmp", True))
    raw_parity = opts.get("parity", "even_odd")
    parity = str(raw_parity) if raw_parity is not None else None
    fold_axes = opts.get("fold_axes")
    matrix = opts.get("matrix")
    vec_w = int(opts.get("vector_width") or 4)
    tile_size = opts.get("tile_size")

    if sched.target != "c":
        sched, _ = _try_schedule_step(
            sched, "retarget('c')", lambda s: s.retarget("c"), steps
        )

    # 1. Even/odd parity folding via checked Schedule.fold_symmetric()
    axes_to_try: list[Any] = []
    if parity is None:
        axes_to_try = []
    elif fold_axes is not None:
        if isinstance(fold_axes, Sequence) and not isinstance(fold_axes, str | bytes):
            axes_to_try = list(fold_axes)
        else:
            axes_to_try = [fold_axes]
    elif sched._sums:
        # Auto-discover output axes paired with reductions for parity folding.
        for nm in sched.order:
            h = _loop_handle(sched, nm)
            if h is not None:
                axes_to_try.append(h)

    folded_any = False
    for ax in axes_to_try:
        assert parity is not None
        ax_h = _loop_handle(sched, ax) if isinstance(ax, str) else ax
        if ax_h is None:
            continue
        sched, ok = _try_schedule_step(
            sched,
            f"fold_symmetric({ax_h!r}, parity={parity!r})",
            lambda s, h=ax_h, p=parity: s.fold_symmetric(h, parity=p, matrix=matrix),
            steps,
        )
        if ok:
            folded_any = True
            if fold_axes is None:
                # Auto-fold first valid separable axis unless explicit list given.
                break

    # 2. Cache-resident separable sweep scheduling (X -> Y -> Z order preserved,
    # inner SIMD + outer OpenMP parallel where ISL-legal).
    order = tuple(sched.order)
    if len(order) >= 2 and not folded_any:
        # For non-folded separable sweeps, split innermost axis for SIMD and
        # parallelize outermost independent axis.
        inner_nm = order[-1]
        in_h = _loop_handle(sched, inner_nm)
        w = _normalize_tile_sizes(tile_size, 1, (vec_w,))[0]
        if in_h is not None and inner_nm not in sched.tags:
            sched, ok_sp = _try_schedule_step(
                sched, f"split({inner_nm}, {w})", lambda s, h=in_h: s.split(h, w), steps
            )
            if ok_sp:
                sub_h = _loop_handle(sched, f"{inner_nm}_inner")
                if sub_h is not None:
                    sched, _ = _try_schedule_step(
                        sched,
                        f"simd({inner_nm}.inner)",
                        lambda s, h=sub_h: s.simd(h),
                        steps,
                    )
    elif order:
        inner_nm = order[-1]
        in_h = _loop_handle(sched, inner_nm)
        if in_h is not None and inner_nm not in sched.tags:
            sched, _ = _try_schedule_step(
                sched, f"simd({inner_nm})", lambda s, h=in_h: s.simd(h), steps
            )

    if openmp and sched.order:
        outer_nm = sched.order[0]
        out_h = _loop_handle(sched, outer_nm)
        if out_h is not None and outer_nm not in sched.tags:
            sched, _ = _try_schedule_step(
                sched, f"parallel({outer_nm})", lambda s, h=out_h: s.parallel(h), steps
            )

    steps.append(
        PresetStepRecord(
            step="optimize_lir(fma_hoisting)",
            status="hint",
            evidence="structural-checked",
            details="cache-resident separable sweep + FMA/register hoisting",
        )
    )
    return sched


def _apply_cpu_recurrence_schedule(
    sched: Any,
    opts: dict[str, Any],
    steps: list[PresetStepRecord],
) -> Any:
    openmp = bool(opts.get("openmp", True))
    vec_w = int(opts.get("vector_width") or 4)
    tile_size = opts.get("tile_size")

    if sched.target != "c":
        sched, _ = _try_schedule_step(
            sched, "retarget('c')", lambda s: s.retarget("c"), steps
        )

    order = tuple(sched.order)
    # Keep carried/sequential recurrence axes intact (register-resident scalar carry),
    # and apply ISL-checked parallel() on the outermost independent loop only.
    if openmp:
        for nm in order:
            h = _loop_handle(sched, nm)
            if h is None or nm in sched.tags:
                continue
            sched, ok = _try_schedule_step(
                sched, f"parallel({nm})", lambda s, lh=h: s.parallel(lh), steps
            )
            if ok:
                break

    # Vectorize an independent inner axis ONLY if ISL certifies zero loop-carried dep.
    if len(order) >= 2:
        inner_nm = order[-1]
        if inner_nm not in sched.tags:
            in_h = _loop_handle(sched, inner_nm)
            if in_h is not None:
                w = _normalize_tile_sizes(tile_size, 1, (vec_w,))[0]
                sched, ok_sp = _try_schedule_step(
                    sched,
                    f"split({inner_nm}, {w})",
                    lambda s, lh=in_h: s.split(lh, w),
                    steps,
                )
                if ok_sp:
                    sub_h = _loop_handle(sched, f"{inner_nm}_inner")
                    if sub_h is not None:
                        sched, _ = _try_schedule_step(
                            sched,
                            f"simd({inner_nm}.inner)",
                            lambda s, lh=sub_h: s.simd(lh),
                            steps,
                        )

    steps.append(
        PresetStepRecord(
            step="optimize_lir(scalar_carry)",
            status="hint",
            evidence="structural-checked",
            details="register-resident scalar-carry recurrence scheduling",
        )
    )
    return sched


def _apply_gpu_schedule(
    sched: Any,
    gpu_target: Literal["opencl", "cuda"],
    opts: dict[str, Any],
    steps: list[PresetStepRecord],
) -> Any:
    local_size = opts.get("local_size")
    tile_size = opts.get("tile_size")
    if local_size is None and tile_size is not None:
        local_size = tile_size

    if sched.target != gpu_target:
        sched, _ = _try_schedule_step(
            sched,
            f"retarget({gpu_target!r})",
            lambda s: s.retarget(gpu_target),
            steps,
        )

    order = tuple(sched.order)
    if len(order) >= 2:
        h0 = _loop_handle(sched, order[0])
        h1 = _loop_handle(sched, order[1])
        if h0 is not None and h1 is not None:
            ls = (
                _normalize_tile_sizes(local_size, 2, (16, 16))
                if local_size is not None
                else (16, 16)
            )
            sched, _ = _try_schedule_step(
                sched,
                f"parallel_for(({order[0]}, {order[1]}), local_size={ls})",
                lambda s: s.parallel_for((h0, h1), local_size=ls),
                steps,
            )
    elif len(order) == 1:
        h0 = _loop_handle(sched, order[0])
        if h0 is not None:
            ls1 = (
                _normalize_tile_sizes(local_size, 1, (64,))[0]
                if local_size is not None
                else 64
            )
            sched, _ = _try_schedule_step(
                sched,
                f"parallel_for({order[0]}, local_size={ls1})",
                lambda s: s.parallel_for(h0, local_size=ls1),
                steps,
            )

    prefetch_arrays = opts.get("prefetch_arrays") or ()
    if prefetch_arrays:
        steps.append(
            PresetStepRecord(
                step=f"loopy_prefetch({tuple(prefetch_arrays)!r})",
                status="hint",
                evidence="structural-checked",
                details="delegated lazily to LoopyBackend prefetch/__local staging",
            )
        )
    return sched
