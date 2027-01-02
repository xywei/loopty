"""Single-entrypoint C codegen and ``CompiledPipeline`` runtime wrapper."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from loopty.pipeline.expr import eval_dim_expr

from .transforms import Pipeline
from .types import (
    _MATH_CALL_RE,
    _NON_IDENT_RE,
    _STAGE_C_CACHE,
    ArenaPlan,
    LoopStage,
    Stage,
    _numpy_dtype_to_c,
    _numpy_dtype_to_ctypes,
    _resolve_numpy_dtype,
)
from .views import (
    _check_pointer,
    _resolve_binding_c_offset,
    _shape_expr_to_c,
    _validate_views,
)


def _rewrite_stage_to_static_inline(
    c_body: str, orig_name: str, inline_name: str
) -> str:
    pat = re.compile(
        rf"(?m)^(?:__attribute__\(\([^)]*\)\)\s*\n)?void\s+{re.escape(orig_name)}\s*\("
    )
    replaced, count = pat.subn(f"static inline void {inline_name}(", c_body, count=1)
    if count == 0:
        raise RuntimeError(
            f"failed to locate C function definition for stage kernel {orig_name!r}"
        )
    return replaced


def _format_c_literal(value: Any, dtype: Any) -> str:
    import numpy as np

    dt = _resolve_numpy_dtype(dtype)
    if dt == np.dtype(np.float32):
        return f"((float)({float(value)!r}))"
    if dt == np.dtype(np.float64):
        return f"((double)({float(value)!r}))"
    if dt == np.dtype(np.bool_):
        return "true" if bool(value) else "false"
    return f"(({_numpy_dtype_to_c(dt)})({int(value)}))"


def _emit_pipeline_c_bundle(
    pipeline: Pipeline,
    *,
    target: str = "c",
    sizes: Mapping[str, int] | None = None,
    alignment: int | None = None,
    simd128: bool = True,
    relaxed_simd: bool = False,
    planned: bool = True,
) -> tuple[str, list[tuple[str, str, bool, Any]], ArenaPlan | None]:
    """Internal pipeline C emitter returning ``(c_source, sig_params, static_plan)``.

    ``planned=False`` computes the place of every buffer from the sizes of the call.
    """
    import loopy as lp
    import numpy as np

    from loopty.backends.wasm import (
        _build_math_preamble,
        _cached_loopy_device_code,
        _lower_simd128_dot_idioms,
        _resolve_stage_for_target,
        _split_helpers_and_body,
        _strip_headers_and_pragmas,
    )
    from loopty.backends.widths import argument_dtype
    from loopty.verify.isl_reading import declining

    if target not in ("c", "wasm"):
        raise ValueError(f"target must be 'c' or 'wasm', got {target!r}")
    if target == "wasm" and relaxed_simd and not simd128:
        raise ValueError("relaxed_simd=True requires simd128=True")

    align = pipeline.alignment if alignment is None else int(alignment)
    merged_sizes = {**pipeline.size_hints, **(sizes or {})}
    try:
        static_plan: ArenaPlan | None = pipeline.plan_arena(
            sizes=merged_sizes, alignment=align
        ) if planned else None
    except ValueError:
        static_plan = None

    seen_helpers: dict[str, str] = {}
    stage_fn_by_key: dict[str, tuple[str, Any, Any]] = {}
    stage_fn_defs: list[str] = []
    stage_call_meta: dict[int, tuple[str, Any, Any]] = {}
    needs_math_h = False
    use_simd = simd128 if target == "wasm" else False

    with declining():
        for flat in pipeline._flat_stages:
            _term, lp_kernel, lowering = _resolve_stage_for_target(
                flat.stage.schedule, target
            )
            fn_name = lp_kernel.default_entrypoint.name
            ckey = (id(lp_kernel), target, use_simd)
            cached_c = _STAGE_C_CACHE.get(ckey)
            if cached_c is not None and cached_c[0] is lp_kernel:
                _, st_math, helpers, main_fn, dedup_key = cached_c
            else:
                raw_c = _cached_loopy_device_code(lp_kernel, lowering)
                st_math = "#include <math.h>" in raw_c
                cleaned = _strip_headers_and_pragmas(
                    raw_c, simd128=use_simd, preserve_openmp=(target == "c")
                )
                helpers_list, main_fn = _split_helpers_and_body(cleaned, fn_name)
                helpers = tuple(helpers_list)
                arg_sig = tuple(
                    (a.name, isinstance(a, lp.ArrayArg), str(a.dtype.numpy_dtype))
                    for a in lp_kernel.default_entrypoint.args
                )
                dedup_key = hashlib.sha256(
                    f"{main_fn}\n{arg_sig!r}".encode()
                ).hexdigest()
                if len(_STAGE_C_CACHE) >= 256:
                    _STAGE_C_CACHE.clear()
                _STAGE_C_CACHE[ckey] = (lp_kernel, st_math, helpers, main_fn, dedup_key)

            if st_math:
                needs_math_h = True
            for sig_key, block in helpers:
                seen_helpers.setdefault(sig_key, block)

            if dedup_key not in stage_fn_by_key:
                safe_base = _NON_IDENT_RE.sub("_", fn_name)
                inline_name = f"__loopty_stage_{len(stage_fn_by_key)}_{safe_base}"
                stage_fn_by_key[dedup_key] = (inline_name, lp_kernel, lowering)
                stage_fn_defs.append(
                    _rewrite_stage_to_static_inline(main_fn, fn_name, inline_name)
                )
            stage_call_meta[flat.index] = stage_fn_by_key[dedup_key]

    sig_params: list[tuple[str, str, bool, Any]] = []
    c_params: list[str] = []
    seen_param_names: set[str] = set()

    for name in pipeline.inputs:
        if name in seen_param_names:
            continue
        seen_param_names.add(name)
        dt = pipeline._buffer_dtypes.get(name, np.dtype(np.float64))
        ctype = _numpy_dtype_to_c(dt)
        if pipeline._buffer_is_scalar.get(name, False):
            c_params.append(f"{ctype} const {name}")
            sig_params.append((name, "input", False, dt))
        elif name in pipeline._output_specs:
            c_params.append(f"{ctype} *__restrict__ {name}")
            sig_params.append((name, "output", True, dt))
        else:
            c_params.append(f"{ctype} const *__restrict__ {name}")
            sig_params.append((name, "input", True, dt))

    for name in pipeline.outputs:
        if name in seen_param_names:
            continue
        seen_param_names.add(name)
        dt = pipeline._buffer_dtypes.get(name, np.dtype(np.float64))
        c_params.append(f"{_numpy_dtype_to_c(dt)} *__restrict__ {name}")
        sig_params.append((name, "output", True, dt))

    c_params.append("uint8_t *__restrict__ arena")
    sig_params.append(("arena", "arena", True, np.dtype(np.uint8)))

    # as the stages declare them; WebAssembly addresses 32 bits
    wide_sizes = target == "c"
    for sname in pipeline.size_params:
        if sname not in seen_param_names:
            seen_param_names.add(sname)
            size_type = np.dtype(np.int64 if wide_sizes else np.int32)
            c_params.append(f"{size_type.name}_t const {sname}")
            sig_params.append((sname, "size", False, size_type))

    for lname in pipeline.loop_count_params:
        if lname not in seen_param_names:
            seen_param_names.add(lname)
            c_params.append(f"int64_t const {lname}")
            sig_params.append((lname, "loop_count", False, np.dtype(np.int64)))

    body_lines: list[str] = []
    if not pipeline._scratch_specs:
        body_lines.append("  (void)arena;")
    elif static_plan is not None:
        body_lines.append(
            f"  /* Liveness-colored scratch arena: {static_plan.arena_bytes} B "
            f"(naive {static_plan.naive_scratch_bytes} B, "
            f"alignment {static_plan.alignment} B) */"
        )
        body_lines += pipeline._stop_where_outgrown({
            name: (spec, static_plan.allocations[name].nbytes)
            for name, spec in pipeline._scratch_specs.items()
        })
        for name, spec in pipeline._scratch_specs.items():
            alloc = static_plan.allocations[name]
            ctype = _numpy_dtype_to_c(spec.dtype or np.float64)
            body_lines.append(
                f"  {ctype} *__restrict__ {name} = "
                f"({ctype} *)(arena + {alloc.offset}ULL);"
            )
            if spec.zero_init:
                body_lines.append(
                    f"  for (size_t _zi_{name} = 0; _zi_{name} < {alloc.nbytes}ULL; "
                    f"++_zi_{name}) {{ (arena + {alloc.offset}ULL)[_zi_{name}] = 0; }}"
                )
    else:
        colors, groups = pipeline._symbolic_color_groups()
        body_lines.append(
            f"  /* Symbolic liveness-colored scratch arena (alignment {align} B) */"
        )
        for color in sorted(groups):
            body_lines.append(f"  size_t _slot_{color}_bytes = 0ULL;")
            for sname in groups[color]:
                sz_expr = pipeline._scratch_nbytes_c(pipeline._scratch_specs[sname])
                body_lines.append(f"  size_t _sz_{sname} = {sz_expr};")
                body_lines.append(
                    f"  if (_sz_{sname} > _slot_{color}_bytes) "
                    f"_slot_{color}_bytes = _sz_{sname};"
                )
            body_lines.append(
                f"  _slot_{color}_bytes = "
                f"((_slot_{color}_bytes + {align - 1}ULL) & ~((size_t){align - 1}ULL));"
            )
        body_lines.append("  size_t _arena_cursor = 0ULL;")
        for color in sorted(groups):
            body_lines.append(f"  size_t _slot_{color}_off = _arena_cursor;")
            body_lines.append(f"  _arena_cursor += _slot_{color}_bytes;")
        for name, spec in pipeline._scratch_specs.items():
            c = colors[name]
            ctype = _numpy_dtype_to_c(spec.dtype or np.float64)
            body_lines.append(
                f"  {ctype} *__restrict__ {name} = "
                f"({ctype} *)(arena + _slot_{c}_off);"
            )
            if spec.zero_init:
                body_lines.append(
                    f"  for (size_t _zi_{name} = 0; _zi_{name} < _sz_{name}; "
                    f"++_zi_{name}) {{ (arena + _slot_{c}_off)[_zi_{name}] = 0; }}"
                )

    flat_cursor = [0]

    def emit_nodes(nodes: Sequence[Stage | LoopStage], indent: str) -> None:
        for node in nodes:
            if isinstance(node, LoopStage):
                body_lines.append(
                    f"{indent}for (int64_t {node.var} = 0; "
                    f"{node.var} < {node.count}; ++{node.var}) {{"
                )
                emit_nodes(node.stages, indent + "  ")
                body_lines.append(f"{indent}}}")
                continue
            flat = pipeline._flat_stages[flat_cursor[0]]
            flat_cursor[0] += 1
            inline_name, lp_kernel, lowering = stage_call_meta[flat.index]
            stage_smap = pipeline._stage_size_maps[flat.index]
            call_args: list[str] = []
            temp_set = set(lowering.temporaries)
            param_names = {p for p, _ in flat.term.params}
            for lp_arg in lp_kernel.default_entrypoint.args:
                aname = lp_arg.name
                is_ptr = isinstance(lp_arg, lp.ArrayArg)
                if aname in param_names:
                    target, off, lit = _resolve_binding_c_offset(
                        flat.resolved_args[aname], pipeline._buffer_shapes, stage_smap
                    )
                    if is_ptr and target is not None:
                        _check_pointer(pipeline, target, lp_arg, flat.stage)
                    if target is None and lit is not None:
                        call_args.append(
                            _format_c_literal(lit, lp_arg.dtype.numpy_dtype)
                        )
                    elif off is not None:
                        call_args.append(f"({target} + ({off}))")
                    elif is_ptr:
                        assert target is not None
                        call_args.append(target)
                    else:
                        ctype = _numpy_dtype_to_c(lp_arg.dtype.numpy_dtype)
                        call_args.append(f"({ctype})({target})")
                elif aname in temp_set and is_ptr:
                    ctype = _numpy_dtype_to_c(lp_arg.dtype.numpy_dtype)
                    dim_c_exprs = [
                        _shape_expr_to_c(d, stage_smap) for d in (lp_arg.shape or (1,))
                    ]
                    concrete_dims: list[int] = []
                    for expr_d in dim_c_exprs:
                        try:
                            concrete_dims.append(eval_dim_expr(expr_d, {}))
                        except ValueError:
                            concrete_dims = []
                            break
                    tmp_local = f"_tmp_s{flat.index}_{aname}"
                    if concrete_dims:
                        numel = 1
                        for d_val in concrete_dims:
                            numel *= max(d_val, 1)
                        body_lines.append(f"{indent}{ctype} {tmp_local}[{numel}];")
                    else:
                        numel_expr = " * ".join(f"(size_t)({e})" for e in dim_c_exprs)
                        body_lines.append(
                            f"{indent}size_t const {tmp_local}_n = {numel_expr};"
                        )
                        body_lines.append(
                            f"{indent}{ctype} {tmp_local}"
                            f"[{tmp_local}_n > 0 ? {tmp_local}_n : 1];"
                        )
                    call_args.append(tmp_local)
                else:
                    mapped = stage_smap.get(aname, aname)
                    ctype = _numpy_dtype_to_c(
                        argument_dtype(lp_arg, lp_kernel.default_entrypoint)
                    )
                    call_args.append(f"({ctype})({_shape_expr_to_c(mapped, {})})")
            body_lines.append(f"{indent}{inline_name}({', '.join(call_args)});")

    emit_nodes(pipeline.stages, "  ")
    export_attr = (
        f'__attribute__((export_name("{pipeline.name}")))\n'
        if target == "wasm"
        else ""
    )
    entrypoint_fn = (
        f"{export_attr}void {pipeline.name}({', '.join(c_params)})\n"
        f"{{\n" + "\n".join(body_lines) + "\n}"
    )
    combined_body = "\n\n".join(
        [*seen_helpers.values(), *stage_fn_defs, entrypoint_fn]
    )
    if target == "wasm":
        combined_body = _lower_simd128_dot_idioms(combined_body, simd128=simd128)
        preamble = _build_math_preamble(combined_body, relaxed_simd=relaxed_simd)
        full_c = f"{preamble}\n\n{combined_body}\n"
    else:
        headers = ["#include <stdint.h>", "#include <stddef.h>", "#include <stdbool.h>"]
        if needs_math_h or _MATH_CALL_RE.search(combined_body):
            headers.append("#include <math.h>")
        full_c = "\n".join(headers) + "\n\n" + combined_body + "\n"
    return full_c, sig_params, static_plan


def emit_pipeline_c(
    pipeline: Pipeline,
    *,
    target: str = "c",
    sizes: Mapping[str, int] | None = None,
    alignment: int | None = None,
    simd128: bool = True,
    relaxed_simd: bool = False,
) -> str:
    """Emit one self-contained C99 or freestanding Wasm file for ``pipeline``."""
    c_source, _sig, _plan = _emit_pipeline_c_bundle(
        pipeline, target=target, sizes=sizes, alignment=alignment,
        simd128=simd128, relaxed_simd=relaxed_simd,
    )
    return c_source


@dataclass
class CompiledPipeline:
    """A compiled single-entrypoint :class:`Pipeline` executable on C or Wasm."""

    pipeline: Pipeline
    target: str
    c_source: str
    sig_params: tuple[tuple[str, str, bool, Any], ...]
    static_arena_plan: ArenaPlan | None = None
    _ctypes_fn: Any = field(default=None, repr=False)
    _lib_path: Path | None = field(default=None, repr=False)
    _wasm_module: Any = field(default=None, repr=False)
    _invocation_count: int = field(default=0, repr=False)
    compile_flags: tuple[str, ...] = ()
    _unplanned: Any = field(default=None, repr=False)
    _for_any_size: CompiledPipeline | None = field(default=None, repr=False)
    #: Whether each call is checked against what the stages need of it.
    check_contract: bool = True

    @property
    def entrypoint_name(self) -> str:
        return self.pipeline.name

    @property
    def stage_count(self) -> int:
        return self.pipeline.stage_count

    @property
    def invocation_count(self) -> int:
        return self._invocation_count

    @property
    def wasm_module(self) -> Any:
        return self._wasm_module

    def for_sizes(self, sizes: Mapping[str, int]) -> CompiledPipeline:
        """This pipeline, or one built without the planned sizes where they differ.

        A plan fixes the place of every buffer in the code. Where ``sizes`` need more
        memory than that, the pipeline is built once more, for any size.
        """
        _validate_views(self.pipeline, sizes)
        plan = self.static_arena_plan
        if plan is None or not self.pipeline._outgrown(plan, sizes):
            return self
        if self._for_any_size is None:
            self._for_any_size = self._unplanned()
        return self._for_any_size

    def run(
        self, *, arena: Any = None, runtime: str | None = None, **kwargs: Any
    ) -> dict[str, Any]:
        """Execute the entire pipeline in ONE entrypoint call and return outputs."""
        import ctypes

        import numpy as np

        from loopty.ir.contract import argument_array, stored_number

        sizes = self.pipeline.call_sizes(kwargs)
        fitting = self.for_sizes(sizes)
        if fitting is not self:
            fitting.check_contract = self.check_contract
            self._invocation_count += 1
            return fitting.run(arena=arena, runtime=runtime, **kwargs)
        if self.check_contract:
            from loopty.pipeline.call_checks import check_pipeline_call

            check_pipeline_call(self.pipeline, kwargs, sizes)
        plan = (
            self.static_arena_plan
            if self.static_arena_plan is not None
            else self.pipeline.plan_arena(sizes=sizes)
        )
        required_bytes = plan.arena_bytes
        if self.static_arena_plan is None and self.pipeline._scratch_specs:
            required_bytes = max(
                required_bytes, self.pipeline._symbolic_arena_bytes(sizes)
            )
        if arena is None:
            arena_buf = np.zeros(
                max(required_bytes, self.pipeline.alignment), dtype=np.uint8
            )
        else:
            arena_buf = np.ascontiguousarray(arena, dtype=np.uint8)
            if arena_buf.nbytes < required_bytes:
                raise ValueError(
                    f"supplied arena has {arena_buf.nbytes} bytes, "
                    f"but pipeline requires at least {required_bytes} bytes"
                )

        if self.target == "wasm":
            assert self._wasm_module is not None
            wasm_args = dict(kwargs)
            wasm_args["arena"] = arena_buf
            for sname in (*self.pipeline.size_params, *self.pipeline.loop_count_params):
                if sname not in wasm_args and sname in sizes:
                    wasm_args[sname] = sizes[sname]
            self._invocation_count += 1
            return self._wasm_module.run(
                self.pipeline.name, runtime=runtime, **wasm_args
            )

        c_args: list[Any] = []
        out_arrays: dict[str, np.ndarray] = {}
        orig_outputs: dict[str, Any] = {}
        for pname, role, is_ptr, dt in self.sig_params:
            if role == "arena":
                c_args.append(arena_buf.ctypes.data_as(ctypes.c_void_p))
            elif role in ("size", "loop_count"):
                if pname not in sizes:
                    raise ValueError(
                        f"missing required size/loop parameter {pname!r} for "
                        f"pipeline {self.pipeline.name!r}"
                    )
                c_args.append(_numpy_dtype_to_ctypes(dt)(int(sizes[pname])))
            elif is_ptr:
                if pname not in kwargs:
                    raise ValueError(
                        f"missing required array argument {pname!r} for "
                        f"pipeline {self.pipeline.name!r}"
                    )
                raw = kwargs[pname]
                orig = raw.numpy() if hasattr(raw, "numpy") else raw
                arr = argument_array(
                    self.pipeline.name, pname, orig, dt,
                    written=role == "output", copied_back=True,
                )
                if role == "output":
                    out_arrays[pname], orig_outputs[pname] = arr, orig
                c_args.append(arr.ctypes.data_as(ctypes.c_void_p))
            else:
                if pname not in kwargs:
                    raise ValueError(
                        f"missing required scalar argument {pname!r} for "
                        f"pipeline {self.pipeline.name!r}"
                    )
                ctype = _numpy_dtype_to_ctypes(dt)
                val = kwargs[pname]
                if dt.kind in "iu":
                    val = stored_number(pname, val, dt)
                c_args.append(
                    ctype(float(val))
                    if dt.kind == "f"
                    else ctype(bool(val) if dt == np.dtype(np.bool_) else int(val))
                )
        self._ctypes_fn(*c_args)
        self._invocation_count += 1
        for pname, arr in out_arrays.items():
            orig = orig_outputs[pname]
            if isinstance(orig, np.ndarray) and orig is not arr:
                orig[...] = arr
        return out_arrays

    def __call__(self, **kwargs: Any) -> dict[str, Any]:
        return self.run(**kwargs)
