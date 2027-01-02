"""Wasm pipeline C driver synthesis and freestanding ``.wasm`` compilation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from loopty.pipeline.wasm_driver.codegen import (
    _emit_rolled_block_c,
    _match_repeated_flat_block,
    _prepare_unique_stage_schedules,
    _resolve_hooks_by_stage,
    _resolve_stage_call_args,
)
from loopty.pipeline.wasm_driver.layout import (
    _DTYPE_TO_C,
    DynamicDimHook,
    WasmArenaLayout,
    _dtype_name,
    plan_wasm_arena,
)
from loopty.pipeline.wasm_driver.runtime import WasmPipelineModule

if TYPE_CHECKING:
    from loopty.pipeline.arena import LoopStage, Pipeline, Stage


def _emit_driver_internal(
    pipeline: Pipeline,
    *,
    entry_name: str = "run_pipeline",
    shape_hints: Mapping[str, int] | None = None,
    alignment: int = 16,
    weights: Sequence[str] | None = None,
    weight_table_arg: bool = True,
    deduplicate_layers: bool = True,
    dim_hooks: Sequence[DynamicDimHook] = (),
) -> tuple[
    dict[str, Any],
    str,
    WasmArenaLayout,
    list[tuple[str, str, bool, bool]],
    tuple[tuple[str, str], ...],
    tuple[str, ...],
    tuple[str, ...],
    dict[str, int],
]:
    import numpy as np

    from loopty.pipeline.arena import BufferSpec, LoopStage

    if not entry_name.isidentifier():
        raise ValueError(
            f"entry_name must be a valid C identifier, got {entry_name!r}"
        )
    merged_sizes = {
        **pipeline.size_hints,
        **{k: int(v) for k, v in (shape_hints or {}).items()},
    }
    layout = plan_wasm_arena(
        pipeline, shape_hints=shape_hints, alignment=alignment, weights=weights
    )
    unique_schedules, stage_infos = _prepare_unique_stage_schedules(
        pipeline, entry_name=entry_name, deduplicate_layers=deduplicate_layers
    )
    hooks_by_idx, mutated_dims = _resolve_hooks_by_stage(pipeline, dim_hooks)
    weight_index_by_name = {s.name: i for i, s in enumerate(layout.weight_slots)}
    stage_args = {
        flat.index: _resolve_stage_call_args(
            pipeline, flat, stage_infos[flat.index], layout,
            weight_table_arg=weight_table_arg,
            weight_index_by_name=weight_index_by_name,
        )
        for flat in pipeline._flat_stages
    }

    entry_c_params: list[str] = []
    abi_params: list[tuple[str, str, bool, bool]] = []
    scalar_params: list[tuple[str, str]] = []
    seen_params: set[str] = set()

    if weight_table_arg:
        entry_c_params.extend([
            "uint8_t *__restrict__ arena",
            "int32_t const *__restrict__ weights_table",
        ])
        abi_params.extend([
            ("arena", "uint8", True, True),
            ("weights_table", "int32", True, False),
        ])
        seen_params.update(("arena", "weights_table"))
    else:
        for slot in (*layout.input_slots, *layout.weight_slots):
            entry_c_params.append(
                f"{_DTYPE_TO_C[slot.dtype]} const *__restrict__ {slot.name}"
            )
            abi_params.append((slot.name, slot.dtype, True, False))
            seen_params.add(slot.name)
        for slot in layout.output_slots:
            entry_c_params.append(
                f"{_DTYPE_TO_C[slot.dtype]} *__restrict__ {slot.name}"
            )
            abi_params.append((slot.name, slot.dtype, True, True))
            seen_params.add(slot.name)
        entry_c_params.append("uint8_t *__restrict__ arena")
        abi_params.append(("arena", "uint8", True, False))
        seen_params.add("arena")

    for name in pipeline.inputs:
        if name in seen_params or not pipeline._buffer_is_scalar.get(name, False):
            continue
        dt_name = _dtype_name(pipeline._buffer_dtypes.get(name, "float64"))
        qual = "" if name in mutated_dims else "const "
        entry_c_params.append(f"{_DTYPE_TO_C[dt_name]} {qual}{name}")
        abi_params.append((name, dt_name, False, False))
        scalar_params.append((name, dt_name))
        seen_params.add(name)

    size_params_out: list[str] = []
    loop_count_params_out: list[str] = []
    for names_src, target_list in (
        (pipeline.size_params, size_params_out),
        (pipeline.loop_count_params, loop_count_params_out),
    ):
        for sname in names_src:
            if sname in seen_params:
                continue
            qual = "" if sname in mutated_dims else "const "
            entry_c_params.append(f"int32_t {qual}{sname}")
            abi_params.append((sname, "int32", False, False))
            target_list.append(sname)
            seen_params.add(sname)

    helper_blocks = list(
        dict.fromkeys(
            h.helper_c.strip()
            for h in dim_hooks
            if h.helper_c and h.helper_c.strip()
        )
    )
    body_lines: list[str] = [
        f"  /* Static {layout.alignment}-byte-aligned Wasm arena: "
        f"{layout.total_bytes} B total (scratch {layout.scratch_bytes} B vs naive "
        f"{layout.naive_scratch_bytes} B) */",
        *pipeline._stop_where_outgrown({
            slot.name: (
                BufferSpec(
                    slot.name, pipeline._buffer_shapes[slot.name], np.dtype(slot.dtype)
                ),
                slot.nbytes,
            )
            for slot in layout.slots
            if slot.shape and slot.name in pipeline._buffer_shapes
        }),
    ]

    def _emit_scratch_decls(base_subtract: int) -> None:
        for slot in layout.scratch_slots:
            if slot.name.startswith("__stage"):
                continue
            ctype = _DTYPE_TO_C[slot.dtype]
            off = slot.offset - base_subtract
            body_lines.append(
                f"  {ctype} *__restrict__ {slot.name} = ({ctype} *)(arena + {off}U);"
            )
            sspec = pipeline._scratch_specs.get(slot.name)
            if sspec is not None and sspec.zero_init:
                body_lines.append(
                    f"  for (size_t _zi_{slot.name} = 0; "
                    f"_zi_{slot.name} < {slot.nbytes}U; ++_zi_{slot.name}) "
                    f"{{ (arena + {off}U)[_zi_{slot.name}] = 0; }}"
                )

    if weight_table_arg:
        if not layout.slots:
            body_lines.append("  (void)arena;")
        if not layout.weight_slots:
            body_lines.append("  (void)weights_table;")
        for slot in layout.input_slots:
            ctype = _DTYPE_TO_C[slot.dtype]
            body_lines.append(
                f"  {ctype} const *__restrict__ {slot.name} = "
                f"({ctype} const *)(arena + {slot.offset}U);"
            )
        for w_idx, slot in enumerate(layout.weight_slots):
            ctype = _DTYPE_TO_C[slot.dtype]
            body_lines.append(
                f"  {ctype} const *__restrict__ {slot.name} = "
                f"weights_table ? ({ctype} const *)(uintptr_t)weights_table[{w_idx}] : "
                f"({ctype} const *)(arena + {slot.offset}U);"
            )
        for slot in layout.output_slots:
            ctype = _DTYPE_TO_C[slot.dtype]
            body_lines.append(
                f"  {ctype} *__restrict__ {slot.name} = "
                f"({ctype} *)(arena + {slot.offset}U);"
            )
        _emit_scratch_decls(0)
    else:
        if not layout.scratch_slots:
            body_lines.append("  (void)arena;")
        _emit_scratch_decls(layout.scratch_base_offset)

    flat_cursor, rolled_counter = [0], [0]
    hooked_indices = set(hooks_by_idx)

    def _emit_hook_lines(flat_idx: int, indent: str) -> None:
        for hook in hooks_by_idx.get(flat_idx, ()):
            stmt = f"{hook.dim_name} = (int32_t)({hook.update_expr});"
            if hook.condition:
                body_lines.extend([
                    f"{indent}if ({hook.condition}) {{",
                    f"{indent}  {stmt}",
                    f"{indent}}}",
                ])
            else:
                body_lines.append(f"{indent}{stmt}")

    def _emit_flat_run(fids: list[int], indent: str) -> None:
        pos, n = 0, len(fids)
        while pos < n:
            matched = (
                _match_repeated_flat_block(
                    fids, pos, stage_infos, stage_args, hooked_indices
                )
                if deduplicate_layers
                else None
            )
            if matched is not None:
                block_len, repeats = matched
                block_fids = [
                    fids[pos + b * block_len : pos + (b + 1) * block_len]
                    for b in range(repeats)
                ]
                bid = rolled_counter[0]
                rolled_counter[0] += 1
                body_lines.extend(
                    _emit_rolled_block_c(
                        block_id=bid, block_fids=block_fids, stage_infos=stage_infos,
                        stage_args=stage_args, weight_table_arg=weight_table_arg,
                        indent=indent,
                    )
                )
                pos += block_len * repeats
                continue
            fid = fids[pos]
            args_str = ", ".join(a.expr for a in stage_args[fid])
            body_lines.append(f"{indent}{stage_infos[fid].export_name}({args_str});")
            _emit_hook_lines(fid, indent)
            pos += 1

    def _emit_nodes(nodes: Sequence[Stage | LoopStage], indent: str) -> None:
        pending: list[int] = []

        def _flush() -> None:
            if pending:
                _emit_flat_run(pending, indent)
                pending.clear()

        for node in nodes:
            if isinstance(node, LoopStage):
                _flush()
                body_lines.append(
                    f"{indent}for (int32_t {node.var} = 0; "
                    f"{node.var} < (int32_t)({node.count}); ++{node.var}) {{"
                )
                _emit_nodes(node.stages, indent + "  ")
                body_lines.append(f"{indent}}}")
            else:
                pending.append(pipeline._flat_stages[flat_cursor[0]].index)
                flat_cursor[0] += 1
        _flush()

    _emit_nodes(pipeline.stages, "  ")
    fn_block = "\n".join([
        f'__attribute__((export_name("{entry_name}")))',
        f"void {entry_name}({', '.join(entry_c_params)}) {{",
        *body_lines,
        "}",
    ])
    driver_c_source = "\n\n".join([*helper_blocks, fn_block]) + "\n"
    return (
        unique_schedules, driver_c_source, layout, abi_params,
        tuple(scalar_params), tuple(size_params_out),
        tuple(loop_count_params_out), merged_sizes,
    )


def emit_wasm_pipeline_driver(
    pipeline: Pipeline,
    *,
    entry_name: str = "run_pipeline",
    shape_hints: Mapping[str, int] | None = None,
    alignment: int = 16,
    weights: Sequence[str] | None = None,
    weight_table_arg: bool = True,
    deduplicate_layers: bool = True,
    dim_hooks: Sequence[DynamicDimHook] = (),
) -> tuple[dict[str, Any], str, WasmArenaLayout]:
    """Synthesize deduplicated schedules, Wasm C driver, and static arena layout."""
    unique_schedules, driver_c_source, layout, *_ = _emit_driver_internal(
        pipeline, entry_name=entry_name, shape_hints=shape_hints,
        alignment=alignment, weights=weights, weight_table_arg=weight_table_arg,
        deduplicate_layers=deduplicate_layers, dim_hooks=dim_hooks,
    )
    return unique_schedules, driver_c_source, layout


def compile_pipeline_wasm(
    pipeline: Pipeline,
    *,
    entry_name: str = "run_pipeline",
    shape_hints: Mapping[str, int] | None = None,
    alignment: int = 16,
    weights: Sequence[str] | None = None,
    weight_table_arg: bool = True,
    deduplicate_layers: bool = True,
    dim_hooks: Sequence[DynamicDimHook] = (),
    simd128: bool = True,
    relaxed_simd: bool = True,
    relaxed_dot_mode: str = "auto",
    opt_level: int = 3,
    fast_math: bool | None = None,
    stack_size: int = 65536,
    check_contract: bool = True,
) -> WasmPipelineModule:
    """Compile a Loopty :class:`~loopty.pipeline.Pipeline` to freestanding ``.wasm``."""
    import numpy as np

    from loopty.backends.fast_math import rounding_step
    from loopty.backends.wasm import WasmKernelSig, WasmParam, compile_wasm_module

    (
        unique_schedules, driver_c_source, layout, abi_params,
        scalar_params, size_params, loop_count_params, merged_sizes,
    ) = _emit_driver_internal(
        pipeline, entry_name=entry_name, shape_hints=shape_hints,
        alignment=alignment, weights=weights, weight_table_arg=weight_table_arg,
        deduplicate_layers=deduplicate_layers, dim_hooks=dim_hooks,
    )
    if fast_math is None and not any(map(rounding_step, unique_schedules.values())):
        fast_math = True
    wmod = compile_wasm_module(
        unique_schedules, simd128=simd128, relaxed_simd=relaxed_simd,
        relaxed_dot_mode=relaxed_dot_mode, opt_level=opt_level,
        fast_math=fast_math, stack_size=stack_size, entry_glue=driver_c_source,
        check_contract=False,  # the module below checks each call of the pipeline
    )
    wparams = tuple(
        WasmParam(
            name=p, dtype=np.dtype(dt_n), is_pointer=ptr, is_output=out,
            is_temporary=False, alignment=layout.alignment,
        )
        for p, dt_n, ptr, out in abi_params
    )
    entry_sig = WasmKernelSig(
        name=entry_name, params=wparams,
        outputs=tuple(p for p, _, _, out in abi_params if out),
        array_args=tuple(p for p, _, ptr, _ in abi_params if ptr),
        value_args=tuple(p for p, _ in scalar_params),
        temporary_args=(), size_params=(*size_params, *loop_count_params),
    )
    all_exports: dict[str, Any] = {entry_name: entry_sig, **wmod.exports}
    wmod.exports[entry_name] = entry_sig
    from loopty.backends.verdict.gather import remember

    built = WasmPipelineModule(
        wasm_bytes=wmod.wasm_bytes, c_source=wmod.c_source,
        driver_c_source=driver_c_source, arena_layout=layout,
        entry_name=entry_name, exports=all_exports,
        unique_schedules=unique_schedules, weight_table_arg=weight_table_arg,
        module=wmod, pipeline_name=pipeline.name, scalar_params=scalar_params,
        size_params=size_params, loop_count_params=loop_count_params,
        _size_hints=merged_sizes, _pipeline=pipeline,
        check_contract=check_contract,
    )
    return remember(built, pipeline)
