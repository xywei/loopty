"""Stage deduplication, call-argument resolution, loop rolling, and dim hooks."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from loopty.pipeline.wasm_driver.layout import (
    _CONST_WORD_RE,
    _DTYPE_TO_C,
    _IDENT_RE,
    _NON_IDENT_RE,
    DynamicDimHook,
    WasmArenaLayout,
)

if TYPE_CHECKING:
    from loopty.pipeline.arena import Pipeline


@dataclass(frozen=True)
class _LoweredStageInfo:
    flat_index: int
    export_name: str
    schedule: Any
    lp_kernel: Any
    lowering: Any
    const_param_names: frozenset[str]


def _parse_const_pointer_params(main_fn_c: str, fn_name: str) -> frozenset[str]:
    m = re.search(
        rf"(?m)^(?:__attribute__\(\([^)]*\)\)\s*\n)?void\s+{re.escape(fn_name)}\s*\(([^)]*)\)",
        main_fn_c,
    )
    if m is None:
        return frozenset()
    const_names: set[str] = set()
    for part in m.group(1).split(","):
        p = part.strip()
        if "*" in p and _CONST_WORD_RE.search(p.split("*", 1)[0]):
            tokens = _IDENT_RE.findall(p)
            if tokens:
                const_names.add(tokens[-1])
    return frozenset(const_names)


def _normalize_fn_body_for_dedup(main_fn: str, fn_name: str) -> str:
    return re.sub(
        rf"(?m)^((?:__attribute__\(\([^)]*\)\)\s*\n)?void\s+){re.escape(fn_name)}(\s*\()",
        r"\1__LOOPTY_STAGE_FN__\2",
        main_fn,
        count=1,
    )


def _prepare_unique_stage_schedules(
    pipeline: Pipeline, *, entry_name: str, deduplicate_layers: bool
) -> tuple[dict[str, Any], dict[int, _LoweredStageInfo]]:
    import loopy as lp

    from loopty.backends.wasm import (
        _cached_loopy_device_code,
        _resolve_for_wasm,
        _split_helpers_and_body,
        _strip_headers_and_pragmas,
    )
    from loopty.schedule import Schedule
    from loopty.verify.isl_reading import declining

    unique_schedules: dict[str, Any] = {}
    dedup_cache: dict[str, tuple[str, Any, Any, Any, frozenset[str]]] = {}
    stage_infos: dict[int, _LoweredStageInfo] = {}
    used_names: set[str] = {entry_name}
    bare_sched_cache: dict[int, Any] = {}

    def _alloc_export_name(base_raw: str, stage_idx: int) -> str:
        base = _NON_IDENT_RE.sub("_", base_raw) or f"stage_{stage_idx}"
        if not base[0].isalpha() and base[0] != "_":
            base = f"k_{base}"
        if deduplicate_layers and base not in used_names:
            used_names.add(base)
            return base
        cand, suffix = f"{base}_s{stage_idx}", 0
        while cand in used_names:
            suffix += 1
            cand = f"{base}_s{stage_idx}_{suffix}"
        used_names.add(cand)
        return cand

    with declining():
        for flat in pipeline._flat_stages:
            obj = flat.stage.schedule
            term, lp_kernel, lowering = _resolve_for_wasm(obj)
            fn_name = lp_kernel.default_entrypoint.name
            raw_c = _cached_loopy_device_code(lp_kernel, lowering)
            cleaned = _strip_headers_and_pragmas(raw_c, simd128=True)
            _helpers, main_fn = _split_helpers_and_body(cleaned, fn_name)
            const_params = _parse_const_pointer_params(main_fn, fn_name)
            arg_sig = tuple(
                (a.name, isinstance(a, lp.ArrayArg), str(a.dtype.numpy_dtype))
                for a in lp_kernel.default_entrypoint.args
            )
            norm_fn = _normalize_fn_body_for_dedup(main_fn, fn_name)
            dedup_key = hashlib.sha256(f"{norm_fn}\n{arg_sig!r}".encode()).hexdigest()

            if deduplicate_layers and dedup_key in dedup_cache:
                exp_name, d_sched, d_k, d_low, d_const = dedup_cache[dedup_key]
            else:
                if isinstance(obj, Schedule):
                    sched = obj if obj.target == "wasm" else obj.retarget("wasm")
                else:
                    sched = bare_sched_cache.get(id(term))
                    if sched is None:
                        sched = bare_sched_cache[id(term)] = Schedule(
                            obj, target="wasm"
                        )
                exp_name = _alloc_export_name(fn_name, flat.index)
                unique_schedules[exp_name] = sched
                d_sched, d_k, d_low, d_const = sched, lp_kernel, lowering, const_params
                if deduplicate_layers:
                    dedup_cache[dedup_key] = (exp_name, d_sched, d_k, d_low, d_const)

            stage_infos[flat.index] = _LoweredStageInfo(
                flat_index=flat.index, export_name=exp_name, schedule=d_sched,
                lp_kernel=d_k, lowering=d_low, const_param_names=d_const,
            )
    return unique_schedules, stage_infos


@dataclass(frozen=True)
class _RenderedArg:
    expr: str
    is_pointer: bool
    ctype: str
    is_const_ptr: bool
    buffer_name: str | None = None
    slice_offset: str | None = None
    is_weight: bool = False
    weight_index: int | None = None
    arena_offset: int | None = None


def _resolve_stage_call_args(
    pipeline: Pipeline,
    flat: Any,
    info: _LoweredStageInfo,
    layout: WasmArenaLayout,
    *,
    weight_table_arg: bool,
    weight_index_by_name: Mapping[str, int],
) -> list[_RenderedArg]:
    import loopy as lp

    from loopty.pipeline.arena import (
        _check_pointer,
        _format_c_literal,
        _resolve_binding_c_offset,
        _shape_expr_to_c,
    )

    stage_smap = pipeline._stage_size_maps[flat.index]
    temp_set = set(info.lowering.temporaries)
    param_names = {p for p, _ in flat.term.params}
    rendered: list[_RenderedArg] = []
    for lp_arg in info.lp_kernel.default_entrypoint.args:
        aname = lp_arg.name
        is_ptr = isinstance(lp_arg, lp.ArrayArg)
        ctype = _DTYPE_TO_C[str(lp_arg.dtype.numpy_dtype.name)]
        is_const = aname in info.const_param_names
        ptr_qual = f"{ctype} const *" if is_const else f"{ctype} *"

        if aname in param_names:
            target, off, lit = _resolve_binding_c_offset(
                flat.resolved_args[aname], pipeline._buffer_shapes, stage_smap
            )
            if target is None and lit is not None:
                rendered.append(
                    _RenderedArg(
                        _format_c_literal(lit, lp_arg.dtype.numpy_dtype),
                        False, ctype, False,
                    )
                )
                continue
            assert target is not None
            if is_ptr:
                _check_pointer(pipeline, target, lp_arg, flat.stage)
                slot = layout.slot_of(target)
                arena_off = (
                    slot.offset
                    if weight_table_arg
                    else (
                        slot.offset - layout.scratch_base_offset
                        if slot.role == "scratch"
                        else None
                    )
                )
                full_expr = (
                    f"({ptr_qual})(({target}) + ({off}))"
                    if off is not None
                    else f"({ptr_qual})({target})"
                )
                rendered.append(
                    _RenderedArg(
                        full_expr, True, ctype, is_const,
                        buffer_name=target, slice_offset=off,
                        is_weight=(target in weight_index_by_name),
                        weight_index=weight_index_by_name.get(target),
                        arena_offset=arena_off,
                    )
                )
            else:
                rendered.append(
                    _RenderedArg(f"({ctype})({target})", False, ctype, False)
                )
        elif aname in temp_set and is_ptr:
            tslot_name = f"__stage{flat.index}_{aname}"
            slot = layout.slot_of(tslot_name)
            rel_off = (
                slot.offset
                if weight_table_arg
                else slot.offset - layout.scratch_base_offset
            )
            rendered.append(
                _RenderedArg(
                    f"({ptr_qual})(arena + {rel_off}U)", True, ctype, is_const,
                    buffer_name=tslot_name, arena_offset=rel_off,
                )
            )
        else:
            mapped = _shape_expr_to_c(stage_smap.get(aname, aname), {})
            rendered.append(_RenderedArg(f"({ctype})({mapped})", False, ctype, False))
    return rendered


def _is_arithmetic_progression(vals: Sequence[int]) -> tuple[bool, int, int]:
    if not vals:
        return False, 0, 0
    if len(vals) == 1:
        return True, vals[0], 0
    stride = vals[1] - vals[0]
    ok = all(vals[i] == vals[0] + i * stride for i in range(len(vals)))
    return ok, vals[0], stride


def _match_repeated_flat_block(
    stage_indices: Sequence[int],
    start_pos: int,
    stage_infos: Mapping[int, _LoweredStageInfo],
    stage_args: Mapping[int, list[_RenderedArg]],
    hooked_indices: set[int],
) -> tuple[int, int] | None:
    n = len(stage_indices)
    max_k = (n - start_pos) // 2
    if max_k < 1:
        return None
    best: tuple[int, int] | None = None
    best_covered = 0

    def _sig(
        fids: Sequence[int],
    ) -> tuple[list[str], list[list[tuple[bool, str, bool]]]]:
        return (
            [stage_infos[f].export_name for f in fids],
            [
                [(a.is_pointer, a.ctype, a.is_const_ptr) for a in stage_args[f]]
                for f in fids
            ],
        )

    for k in range(1, max_k + 1):
        base_fids = stage_indices[start_pos : start_pos + k]
        if any(f in hooked_indices for f in base_fids):
            continue
        base_sig = _sig(base_fids)
        repeats = 1
        while start_pos + (repeats + 1) * k <= n:
            lo = start_pos + repeats * k
            cand = stage_indices[lo : lo + k]
            if any(f in hooked_indices for f in cand) or _sig(cand) != base_sig:
                break
            repeats += 1
        if repeats >= 2 and k * repeats > best_covered:
            best_covered, best = k * repeats, (k, repeats)
    return best


def _emit_rolled_block_c(
    *,
    block_id: int,
    block_fids: Sequence[Sequence[int]],
    stage_infos: Mapping[int, _LoweredStageInfo],
    stage_args: Mapping[int, list[_RenderedArg]],
    weight_table_arg: bool,
    indent: str,
) -> list[str]:
    n_layers, block_len = len(block_fids), len(block_fids[0])
    loop_var = f"_layer_{block_id}"
    pre_lines: list[str] = []
    call_lines: list[str] = []

    for j in range(block_len):
        info = stage_infos[block_fids[0][j]]
        call_arg_exprs: list[str] = []
        for a_idx in range(len(stage_args[block_fids[0][j]])):
            per_layer = [stage_args[block_fids[li][j]][a_idx] for li in range(n_layers)]
            first = per_layer[0]
            if all(a.expr == first.expr for a in per_layer):
                call_arg_exprs.append(first.expr)
                continue
            ptr_qual = (
                f"{first.ctype} const *" if first.is_const_ptr else f"{first.ctype} *"
            )
            if (
                weight_table_arg
                and first.is_pointer
                and all(
                    not a.is_weight
                    and a.arena_offset is not None
                    and a.slice_offset is None
                    for a in per_layer
                )
            ):
                offs = [int(a.arena_offset) for a in per_layer]  # type: ignore[arg-type]
                if all(o == offs[0] for o in offs):
                    call_arg_exprs.append(f"({ptr_qual})(arena + {offs[0]}U)")
                else:
                    arr_name = f"_blk{block_id}_s{j}_a{a_idx}_off"
                    pre_lines.append(
                        f"{indent}uint32_t const {arr_name}[{n_layers}] = "
                        f"{{ {', '.join(f'{o}U' for o in offs)} }};"
                    )
                    call_arg_exprs.append(
                        f"({ptr_qual})(arena + {arr_name}[{loop_var}])"
                    )
                continue
            if (
                weight_table_arg
                and first.is_pointer
                and all(
                    a.is_weight
                    and a.weight_index is not None
                    and a.arena_offset is not None
                    and a.slice_offset is None
                    for a in per_layer
                )
            ):
                w_idx = [int(a.weight_index) for a in per_layer]  # type: ignore[arg-type]
                offs = [int(a.arena_offset) for a in per_layer]  # type: ignore[arg-type]
                off_arr = f"_blk{block_id}_s{j}_a{a_idx}_off"
                pre_lines.append(
                    f"{indent}uint32_t const {off_arr}[{n_layers}] = "
                    f"{{ {', '.join(f'{o}U' for o in offs)} }};"
                )
                is_ap, start_i, stride_i = _is_arithmetic_progression(w_idx)
                if is_ap:
                    wt_idx_expr = (
                        f"{start_i} + {loop_var} * {stride_i}"
                        if stride_i != 1
                        else (f"{start_i} + {loop_var}" if start_i else loop_var)
                    )
                else:
                    wt_arr = f"_blk{block_id}_s{j}_a{a_idx}_widx"
                    pre_lines.append(
                        f"{indent}int32_t const {wt_arr}[{n_layers}] = "
                        f"{{ {', '.join(str(i) for i in w_idx)} }};"
                    )
                    wt_idx_expr = f"{wt_arr}[{loop_var}]"
                call_arg_exprs.append(
                    f"(weights_table ? ({ptr_qual})(uintptr_t)"
                    f"weights_table[{wt_idx_expr}] : "
                    f"({ptr_qual})(arena + {off_arr}[{loop_var}]))"
                )
                continue
            tbl_name = f"_blk{block_id}_s{j}_a{a_idx}"
            ptr_decl = (
                f"{first.ctype} const *const"
                if first.is_const_ptr
                else f"{first.ctype} *const"
            )
            decl = ptr_decl if first.is_pointer else f"{first.ctype} const"
            pre_lines.append(
                f"{indent}{decl} {tbl_name}[{n_layers}] = "
                f"{{ {', '.join(a.expr for a in per_layer)} }};"
            )
            call_arg_exprs.append(f"{tbl_name}[{loop_var}]")
        call_lines.append(f"{indent}  {info.export_name}({', '.join(call_arg_exprs)});")

    return [
        *pre_lines,
        f"{indent}for (int32_t {loop_var} = 0; "
        f"{loop_var} < {n_layers}; ++{loop_var}) {{",
        *call_lines,
        f"{indent}}}",
    ]


def _resolve_hooks_by_stage(
    pipeline: Pipeline, dim_hooks: Sequence[DynamicDimHook]
) -> tuple[dict[int, list[DynamicDimHook]], set[str]]:
    hooks_by_idx: dict[int, list[DynamicDimHook]] = {}
    mutated_dims: set[str] = set()
    valid_dims = set(pipeline.size_params) | set(pipeline.loop_count_params)
    for hook in dim_hooks:
        if hook.dim_name not in valid_dims:
            raise ValueError(
                f"DynamicDimHook dim_name {hook.dim_name!r} is not a pipeline "
                f"dimension parameter (available: {sorted(valid_dims)})"
            )
        mutated_dims.add(hook.dim_name)
        if isinstance(hook.after_stage, int) and not isinstance(hook.after_stage, bool):
            if not (0 <= hook.after_stage < len(pipeline._flat_stages)):
                raise ValueError(
                    f"DynamicDimHook after_stage index {hook.after_stage} out "
                    f"of range [0, {len(pipeline._flat_stages)})"
                )
            hooks_by_idx.setdefault(hook.after_stage, []).append(hook)
        else:
            tname = str(hook.after_stage)
            matched = [
                f.index
                for f in pipeline._flat_stages
                if f.stage.name == tname or f.term.name == tname
            ]
            if not matched:
                raise ValueError(
                    f"DynamicDimHook after_stage {tname!r} matched no "
                    f"stage in pipeline {pipeline.name!r}"
                )
            for idx_m in matched:
                hooks_by_idx.setdefault(idx_m, []).append(hook)
    return hooks_by_idx, mutated_dims
