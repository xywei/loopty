# SPDX-License-Identifier: MIT
"""Checked ``LIRSchedule`` transform passes for ragged CSR and generic LIR presets."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from .registry import PresetStepRecord
from .schedule_passes import _loop_handle


def _find_lir_gather_and_ragged_loops(kernel: Any) -> dict[str, Any]:
    """Inspect an ``LIRKernel`` AST for outer, ragged, and indirect-gather loops."""
    from loopty.ir.lir import LIRFor, LIRLet, LIRLoad, LIRVar

    info: dict[str, Any] = {
        "outer_loops": [],
        "ragged_loops": [],
        "gathers": [],  # list of (loop_var, array_name)
    }

    def _expr_has_load(expr: Any) -> bool:
        if isinstance(expr, LIRLoad):
            return True
        for attr in ("left", "right", "operand", "cond", "then_expr", "else_expr"):
            sub = getattr(expr, attr, None)
            if sub is not None and _expr_has_load(sub):
                return True
        for seq_attr in ("args", "indices"):
            for sub in getattr(expr, seq_attr, ()) or ():
                if _expr_has_load(sub):
                    return True
        return False

    def _find_indirect_loads(
        stmts: Sequence[Any], active_loop: str, out: list[tuple[str, str]]
    ) -> None:
        for st in stmts:
            for attr in ("value", "cond", "start", "stop"):
                sub = getattr(st, attr, None)
                if sub is not None:
                    _walk_expr_for_gather(sub, active_loop, out)
            for idx in getattr(st, "indices", ()) or ():
                _walk_expr_for_gather(idx, active_loop, out)
            for blk_attr in ("body", "then_body", "else_body"):
                blk = getattr(st, blk_attr, None)
                if blk:
                    _find_indirect_loads(blk, active_loop, out)

    def _walk_expr_for_gather(
        expr: Any, active_loop: str, out: list[tuple[str, str]]
    ) -> None:
        if isinstance(expr, LIRLoad):
            # Indirect gather: array indexed by a load that references active_loop.
            for idx in expr.indices:
                if isinstance(idx, LIRLoad) and _expr_uses_var(idx, active_loop):
                    pair = (active_loop, expr.buffer)
                    if pair not in out:
                        out.append(pair)
            for idx in expr.indices:
                _walk_expr_for_gather(idx, active_loop, out)
            return
        for attr in ("left", "right", "operand", "cond", "then_expr", "else_expr"):
            sub = getattr(expr, attr, None)
            if sub is not None:
                _walk_expr_for_gather(sub, active_loop, out)
        for sub in getattr(expr, "args", ()) or ():
            _walk_expr_for_gather(sub, active_loop, out)

    def _expr_uses_var(expr: Any, var: str) -> bool:
        if isinstance(expr, LIRVar):
            return expr.name == var
        for attr in ("left", "right", "operand", "cond", "then_expr", "else_expr"):
            sub = getattr(expr, attr, None)
            if sub is not None and _expr_uses_var(sub, var):
                return True
        for seq_attr in ("args", "indices"):
            for sub in getattr(expr, seq_attr, ()) or ():
                if _expr_uses_var(sub, var):
                    return True
        return False

    def _walk_block(stmts: Sequence[Any], depth: int, let_from_load: set[str]) -> None:
        local_loaded = set(let_from_load)
        for st in stmts:
            if isinstance(st, LIRLet):
                if _expr_has_load(st.value):
                    local_loaded.add(st.name)
            elif isinstance(st, LIRFor):
                if depth == 0:
                    info["outer_loops"].append(st.var)
                start_ragged = (
                    isinstance(st.start, LIRVar) and st.start.name in local_loaded
                ) or _expr_has_load(st.start)
                stop_ragged = (
                    isinstance(st.stop, LIRVar) and st.stop.name in local_loaded
                ) or _expr_has_load(st.stop)
                if start_ragged or stop_ragged:
                    info["ragged_loops"].append(st.var)
                    _find_indirect_loads(st.body, st.var, info["gathers"])
                _walk_block(st.body, depth + 1, local_loaded)
            else:
                for blk_attr in ("body", "then_body", "else_body"):
                    blk = getattr(st, blk_attr, None)
                    if blk:
                        _walk_block(blk, depth + 1, local_loaded)

    _walk_block(kernel.body, 0, set())
    return info


def _make_inner_region_schedule_fn(
    *, vector_width: int = 4, tile_size: int | None = None
) -> Any:
    """Build a checked Schedule callback for ``LIRSchedule.on_region(...)``."""

    def _transform(s: Any) -> Any:
        order = tuple(s.order)
        if len(order) >= 2:
            # Unroll fixed chunk loop and split+vectorize inner dense axis.
            outer_h = _loop_handle(s, order[0])
            inner_h = _loop_handle(s, order[-1])
            cur = s
            if outer_h is not None:
                try:
                    cur = cur.unroll(outer_h)
                except Exception:  # noqa: BLE001
                    pass
            if inner_h is not None:
                w = int(tile_size) if tile_size is not None else int(vector_width)
                try:
                    cur = cur.split(inner_h, w)
                    sub_h = _loop_handle(cur, f"{order[-1]}_inner")
                    if sub_h is not None:
                        cur = cur.vectorize(sub_h, w)
                except Exception:  # noqa: BLE001
                    try:
                        cur = cur.simd(inner_h)
                    except Exception:  # noqa: BLE001
                        pass
            return cur
        if len(order) == 1:
            h = _loop_handle(s, order[0])
            if h is not None:
                w = int(tile_size) if tile_size is not None else int(vector_width)
                try:
                    cur = s.split(h, w)
                    sub_h = _loop_handle(cur, f"{order[0]}_inner")
                    if sub_h is not None:
                        cur = cur.simd(sub_h)
                    return cur
                except Exception:  # noqa: BLE001
                    pass
        return s

    return _transform


def _apply_cpu_ragged_csr_lir(
    lsched: Any,
    opts: dict[str, Any],
    steps: list[PresetStepRecord],
) -> Any:
    chunk_size = int(opts.get("chunk_size") or 4)
    vec_w = int(opts.get("vector_width") or 4)
    tile_size = opts.get("tile_size")
    openmp = bool(opts.get("openmp", True))
    certify = bool(opts.get("certify", False))
    strict_soundness = opts.get("strict_soundness")
    contract = opts.get("disjoint_contract")

    ast_info = _find_lir_gather_and_ragged_loops(lsched.kernel)

    # 1. stage_gather on indirect gather reads inside ragged loop(s).
    gather_loop = opts.get("gather_loop")
    gather_array = opts.get("gather_array")
    gathers: list[tuple[str, str]]
    if gather_loop and gather_array:
        gathers = [(str(gather_loop), str(gather_array))]
    else:
        gathers = list(ast_info["gathers"])

    for g_loop, g_arr in gathers:
        try:
            lsched = lsched.stage_gather(g_loop, g_arr)
            ev = lsched.history[-1].evidence if lsched.history else "structural-checked"
            steps.append(
                PresetStepRecord(
                    step=f"stage_gather({g_loop!r}, {g_arr!r})",
                    status="applied",
                    evidence=ev,
                )
            )
        except Exception as exc:  # noqa: BLE001
            steps.append(
                PresetStepRecord(
                    step=f"stage_gather({g_loop!r}, {g_arr!r})",
                    status="skipped",
                    evidence="structural-checked",
                    details=str(exc),
                )
            )

    # 2. chunk_ragged on ragged loop(s).
    ragged_loop = opts.get("ragged_loop")
    ragged_loops = [str(ragged_loop)] if ragged_loop else list(ast_info["ragged_loops"])
    chunk_region_names: list[str] = []
    for r_loop in ragged_loops:
        reg_name = f"{r_loop}_chunk{chunk_size}"
        try:
            lsched = lsched.chunk_ragged(r_loop, chunk_size, region_name=reg_name)
            ev = lsched.history[-1].evidence if lsched.history else "structural-checked"
            steps.append(
                PresetStepRecord(
                    step=(
                        f"chunk_ragged({r_loop!r}, {chunk_size}, "
                        f"region_name={reg_name!r})"
                    ),
                    status="applied",
                    evidence=ev,
                )
            )
            chunk_region_names.append(reg_name)
        except Exception as exc:  # noqa: BLE001
            steps.append(
                PresetStepRecord(
                    step=f"chunk_ragged({r_loop!r}, {chunk_size})",
                    status="skipped",
                    evidence="structural-checked",
                    details=str(exc),
                )
            )

    # 3. parallelize_disjoint on outer loop when openmp=True.
    if openmp:
        par_loop = opts.get("parallel_loop")
        par_candidates = (
            [str(par_loop)] if par_loop else list(ast_info["outer_loops"][:1])
        )
        for p_loop in par_candidates:
            try:
                lsched = lsched.parallelize_disjoint(p_loop, contract=contract)
                ev = (
                    lsched.history[-1].evidence
                    if lsched.history
                    else "structural-checked"
                )
                steps.append(
                    PresetStepRecord(
                        step=f"parallelize_disjoint({p_loop!r})",
                        status="applied",
                        evidence=ev,
                    )
                )
            except Exception as exc:  # noqa: BLE001
                steps.append(
                    PresetStepRecord(
                        step=f"parallelize_disjoint({p_loop!r})",
                        status="skipped",
                        evidence="structural-checked",
                        details=str(exc),
                    )
                )

    # 4. on_region inner checked Schedule tile/unroll/vectorize.
    regions = lsched.regions()
    target_regions = [
        r
        for r in regions
        if r.liftable and (not chunk_region_names or r.name in chunk_region_names)
    ]
    if not target_regions:
        target_regions = [r for r in regions if r.liftable]

    inner_fn = _make_inner_region_schedule_fn(
        vector_width=vec_w,
        tile_size=int(tile_size) if isinstance(tile_size, int) else None,
    )
    for reg in target_regions:
        try:
            lsched = lsched.on_region(
                reg.name,
                inner_fn,
                optimize=True,
                certify=certify,
                strict_soundness=strict_soundness,
            )
            ev = lsched.history[-1].evidence if lsched.history else "ISL-decided"
            steps.append(
                PresetStepRecord(
                    step=f"on_region({reg.name!r}, unroll+split+vectorize)",
                    status="applied",
                    evidence=ev,
                )
            )
        except Exception as exc:  # noqa: BLE001
            steps.append(
                PresetStepRecord(
                    step=f"on_region({reg.name!r})",
                    status="skipped",
                    evidence="ISL-decided",
                    details=str(exc),
                )
            )

    # 5. optimize_lir().
    lsched = lsched.optimize_lir()
    steps.append(
        PresetStepRecord(
            step="optimize_lir()",
            status="applied",
            evidence="structural-checked",
        )
    )
    return lsched


def _apply_generic_lir_preset(
    lsched: Any,
    preset_name: str,
    opts: dict[str, Any],
    steps: list[PresetStepRecord],
    *,
    force_openmp: bool | None = None,
) -> Any:
    openmp = bool(opts.get("openmp", True) if force_openmp is None else force_openmp)
    certify = bool(opts.get("certify", False))
    strict_soundness = opts.get("strict_soundness")
    vec_w = int(opts.get("vector_width") or 4)
    tile_size = opts.get("tile_size")
    contract = opts.get("disjoint_contract")

    from loopty.ir.lir import LIRFor, LIRWhile

    # For recurrence preset, hoist loop-invariant pure bindings first.
    if preset_name == "cpu_recurrence":
        for st in lsched.kernel.body:
            if isinstance(st, LIRWhile) and st.name:
                try:
                    lsched = lsched.hoist_invariant(st.name)
                    steps.append(
                        PresetStepRecord(
                            step=f"hoist_invariant({st.name!r})",
                            status="applied",
                            evidence="structural-checked",
                        )
                    )
                except Exception as exc:  # noqa: BLE001
                    steps.append(
                        PresetStepRecord(
                            step=f"hoist_invariant({st.name!r})",
                            status="skipped",
                            evidence="structural-checked",
                            details=str(exc),
                        )
                    )
            elif isinstance(st, LIRFor):
                for inner in st.body:
                    if isinstance(inner, LIRFor):
                        try:
                            lsched = lsched.hoist_invariant(inner.var)
                            steps.append(
                                PresetStepRecord(
                                    step=f"hoist_invariant({inner.var!r})",
                                    status="applied",
                                    evidence="structural-checked",
                                )
                            )
                        except Exception as exc:  # noqa: BLE001
                            steps.append(
                                PresetStepRecord(
                                    step=f"hoist_invariant({inner.var!r})",
                                    status="skipped",
                                    evidence="structural-checked",
                                    details=str(exc),
                                )
                            )

    if openmp:
        for st in lsched.kernel.body:
            if isinstance(st, LIRFor) and not st.parallel:
                try:
                    lsched = lsched.parallelize_disjoint(st.var, contract=contract)
                    ev = (
                        lsched.history[-1].evidence
                        if lsched.history
                        else "structural-checked"
                    )
                    steps.append(
                        PresetStepRecord(
                            step=f"parallelize_disjoint({st.var!r})",
                            status="applied",
                            evidence=ev,
                        )
                    )
                    break
                except Exception as exc:  # noqa: BLE001
                    steps.append(
                        PresetStepRecord(
                            step=f"parallelize_disjoint({st.var!r})",
                            status="skipped",
                            evidence="structural-checked",
                            details=str(exc),
                        )
                    )

    if preset_name != "cpu_recurrence":
        inner_fn = _make_inner_region_schedule_fn(
            vector_width=vec_w,
            tile_size=int(tile_size) if isinstance(tile_size, int) else None,
        )
        for reg in lsched.regions():
            if not reg.liftable:
                continue
            try:
                lsched = lsched.on_region(
                    reg.name,
                    inner_fn,
                    optimize=True,
                    certify=certify,
                    strict_soundness=strict_soundness,
                )
                ev = lsched.history[-1].evidence if lsched.history else "ISL-decided"
                steps.append(
                    PresetStepRecord(
                        step=f"on_region({reg.name!r})",
                        status="applied",
                        evidence=ev,
                    )
                )
            except Exception as exc:  # noqa: BLE001
                steps.append(
                    PresetStepRecord(
                        step=f"on_region({reg.name!r})",
                        status="skipped",
                        evidence="ISL-decided",
                        details=str(exc),
                    )
                )

    lsched = lsched.optimize_lir()
    steps.append(
        PresetStepRecord(
            step="optimize_lir()",
            status="applied",
            evidence="structural-checked",
        )
    )
    return lsched
