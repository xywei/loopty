"""View validation, C offset resolution, and stage buffer normalization."""

from __future__ import annotations

import numbers
import re
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from loopty.ir.expr import (
    ADD_TYPES,
    FLOORDIV_TYPES,
    PRODUCT_TYPES,
    REMAINDER_TYPES,
    VAR_TYPES,
)
from loopty.pipeline.expr import (
    eval_dim_expr,
    parse_dim,
)

from .types import (
    _RW_PARAMS_CACHE,
    BufferSpec,
    IndexView,
    ReshapeView,
    SliceRef,
    Stage,
    SubView,
    _is_concrete_dim,
)


def _shape_expr_to_c(expr: Any, size_map: Mapping[str, str]) -> str:
    if isinstance(expr, numbers.Integral):
        return str(int(expr))
    if isinstance(expr, str):
        expr = size_map.get(expr, expr)
        if "//" in expr:  # which starts a comment in C
            return _shape_expr_to_c(parse_dim(expr), {})
        return expr
    if isinstance(expr, VAR_TYPES):
        mapped = size_map.get(expr.name, expr.name)
        return mapped if mapped == expr.name else _shape_expr_to_c(mapped, {})
    if isinstance(expr, ADD_TYPES):
        return (
            "(" + " + ".join(_shape_expr_to_c(c, size_map) for c in expr.children) + ")"
        )
    if isinstance(expr, PRODUCT_TYPES):
        return (
            "(" + " * ".join(_shape_expr_to_c(c, size_map) for c in expr.children) + ")"
        )
    if isinstance(expr, FLOORDIV_TYPES):
        return (
            f"({_shape_expr_to_c(expr.numerator, size_map)} / "
            f"{_shape_expr_to_c(expr.denominator, size_map)})"
        )
    if isinstance(expr, REMAINDER_TYPES):
        return (
            f"({_shape_expr_to_c(expr.numerator, size_map)} % "
            f"{_shape_expr_to_c(expr.denominator, size_map)})"
        )
    from lanky.ir import Var

    from loopty.ir.expr import render_expr
    from loopty.ir.visitor import substitute_expr

    renamed = substitute_expr(expr, {k: Var(v) for k, v in size_map.items()})
    return render_expr(renamed)


def _binding_target(value: Any) -> tuple[str | None, str | None, Any]:
    if isinstance(value, str):
        text = value.strip()
        if text.isidentifier():
            return text, None, None
        if "+" in text:
            head, tail = text.split("+", 1)
            head = head.strip()
            if head.isidentifier():
                return head, tail.strip(), None
        return text, None, None
    if isinstance(value, SliceRef | SubView):
        off = str(value.offset) if value.offset not in (0, "0", "") else None
        return value.buffer, off, None
    if isinstance(value, IndexView):
        return value.buffer, f"__index__:{value.index}", None
    if isinstance(value, ReshapeView):
        return value.buffer, None, None
    if isinstance(value, int | float | complex) or isinstance(value, numbers.Number):
        return None, None, value
    raise TypeError(f"unsupported stage argument binding: {value!r}")


def _subst_c_expr(expr: str, stage_smap: Mapping[str, str]) -> str:
    if not stage_smap:
        return expr
    out = expr
    for k, v in stage_smap.items():
        if k != v and k in out:
            c_text = _shape_expr_to_c(v, {})
            out = re.sub(rf"\b{re.escape(k)}\b", f"({c_text})", out)
    return out


def _resolve_binding_c_offset(
    value: Any,
    buffer_shapes: Mapping[str, tuple[Any, ...]],
    stage_smap: Mapping[str, str],
) -> tuple[str | None, str | None, Any]:
    if isinstance(value, IndexView):
        buf_shape = buffer_shapes.get(value.buffer, ())
        if len(buf_shape) < 2:
            raise ValueError(
                f"IndexView on buffer {value.buffer!r} requires rank >= 2, "
                f"got shape {buf_shape!r}"
            )
        trailing = buf_shape[1:]
        concrete = [_is_concrete_dim(ax) for ax in trailing]
        if all(c is not None for c in concrete):
            stride = 1
            for c in concrete:
                assert c is not None
                stride *= c
            if isinstance(value.index, int):
                off_val = value.index * stride
                return value.buffer, (None if off_val == 0 else str(off_val)), None
            idx_s = _subst_c_expr(value.index.strip(), stage_smap)
            off_s = None if idx_s == "0" else f"(({idx_s}) * {stride})"
            return value.buffer, off_s, None
        if value.index in (0, "0"):
            return value.buffer, None, None
        stride_c = " * ".join(
            f"({_shape_expr_to_c(ax, stage_smap)})" for ax in trailing
        )
        idx_c = (
            str(value.index)
            if isinstance(value.index, int)
            else _subst_c_expr(value.index.strip(), stage_smap)
        )
        return value.buffer, f"(({idx_c}) * ({stride_c}))", None
    if isinstance(value, ReshapeView):
        return value.buffer, None, None
    if isinstance(value, SubView):
        if value.offset in (0, "0", ""):
            return value.buffer, None, None
        off = (
            str(value.offset)
            if isinstance(value.offset, int)
            else _subst_c_expr(value.offset.strip(), stage_smap)
        )
        return value.buffer, off, None
    return _binding_target(value)


def _try_eval_numel(shape: Sequence[Any], sizes: Mapping[str, int]) -> int | None:
    if not shape:
        return None
    total = 1
    for ax in shape:
        try:
            d = eval_dim_expr(ax, sizes)
        except ValueError:
            return None
        if d < 0:
            raise ValueError(f"negative dimension {d} in shape {tuple(shape)!r}")
        total *= d
    return total


def _try_eval_int(
    expr: int | str, sizes: Mapping[str, int], skip: set[str]
) -> int | None:
    if isinstance(expr, int):
        return expr
    s = expr.strip()
    if s in skip:
        return None
    try:
        return eval_dim_expr(s, sizes)
    except ValueError:
        return None


def _validate_views(pipeline: Any, sizes: Mapping[str, int]) -> None:
    from loopty.ir.term import ArrType

    for flat in pipeline._flat_stages:
        stage_label = flat.stage.name or flat.term.name
        stage_smap = pipeline._stage_size_maps.get(flat.index, {})
        loop_vars = {lp.var for lp in flat.loop_stack}
        for pname, ptype in flat.term.params:
            if not isinstance(ptype, ArrType):
                continue
            binding = flat.resolved_args[pname]
            if isinstance(binding, IndexView):
                buf_shape = pipeline._buffer_shapes.get(binding.buffer, ())
                if len(buf_shape) < 2:
                    raise ValueError(
                        f"IndexView on buffer {binding.buffer!r} in stage "
                        f"{stage_label!r} param {pname!r} requires rank >= 2, "
                        f"got shape {buf_shape!r}"
                    )
                if len(buf_shape) - 1 != len(ptype.axes):
                    raise ValueError(
                        f"IndexView on buffer {binding.buffer!r} (shape "
                        f"{buf_shape!r}) yields rank {len(buf_shape) - 1}, "
                        f"incompatible with stage {stage_label!r} param "
                        f"{pname!r} rank {len(ptype.axes)}"
                    )
                dim0 = _try_eval_numel((buf_shape[0],), sizes)
                idx_val = _try_eval_int(binding.index, sizes, loop_vars)
                if (
                    idx_val is None
                    and isinstance(binding.index, str)
                    and dim0 is not None
                ):
                    stripped = binding.index.strip()
                    for lp in flat.loop_stack:
                        if lp.var == stripped:
                            cnt = _try_eval_int(lp.count, sizes, set())
                            if cnt is not None and cnt > dim0:
                                raise ValueError(
                                    f"IndexView on buffer {binding.buffer!r} "
                                    f"indexed by loop {lp.var!r} (count {cnt}) "
                                    f"exceeds leading axis size {dim0}"
                                )
                            break
                if idx_val is not None:
                    if idx_val < 0:
                        raise ValueError(
                            f"IndexView on buffer {binding.buffer!r} index "
                            f"{idx_val} must be non-negative"
                        )
                    if dim0 is not None and idx_val >= dim0:
                        raise ValueError(
                            f"IndexView on buffer {binding.buffer!r} index "
                            f"{idx_val} out of bounds for leading axis size {dim0}"
                        )
            elif isinstance(binding, ReshapeView):
                if len(binding.shape) != len(ptype.axes):
                    raise ValueError(
                        f"ReshapeView on buffer {binding.buffer!r} shape "
                        f"{binding.shape!r} rank {len(binding.shape)} does not "
                        f"match stage {stage_label!r} param {pname!r} rank "
                        f"{len(ptype.axes)}"
                    )
                buf_shape = pipeline._buffer_shapes.get(binding.buffer, ())
                buf_n = _try_eval_numel(buf_shape, sizes)
                view_n = _try_eval_numel(binding.shape, sizes)
                if buf_n is not None and view_n is not None and buf_n != view_n:
                    raise ValueError(
                        f"ReshapeView on buffer {binding.buffer!r} shape "
                        f"{binding.shape!r} has {view_n} elements, expected "
                        f"{buf_n} for buffer shape {buf_shape!r}"
                    )
            elif isinstance(binding, SubView):
                if binding.shape is not None and len(binding.shape) != len(ptype.axes):
                    raise ValueError(
                        f"SubView on buffer {binding.buffer!r} shape "
                        f"{binding.shape!r} rank {len(binding.shape)} does not "
                        f"match stage {stage_label!r} param {pname!r} rank "
                        f"{len(ptype.axes)}"
                    )
                buf_shape = pipeline._buffer_shapes.get(binding.buffer, ())
                buf_n = _try_eval_numel(buf_shape, sizes)
                view_shape = (
                    binding.shape
                    if binding.shape is not None
                    else tuple(_subst_axis(ax, stage_smap) for ax in ptype.axes)
                )
                view_n = _try_eval_numel(view_shape, sizes)
                off_val = _try_eval_int(binding.offset, sizes, loop_vars)
                if off_val is not None:
                    if off_val < 0:
                        raise ValueError(
                            f"SubView on buffer {binding.buffer!r} offset "
                            f"{off_val} must be non-negative"
                        )
                    if (
                        buf_n is not None
                        and view_n is not None
                        and off_val + view_n > buf_n
                    ):
                        raise ValueError(
                            f"SubView on buffer {binding.buffer!r} covers "
                            f"elements [{off_val}, {off_val + view_n}), "
                            f"exceeding buffer size {buf_n}"
                        )


def _stage_term(stage: Stage) -> Any:
    obj = stage.schedule
    if hasattr(obj, "term"):
        return obj.term
    if hasattr(obj, "trace"):
        return obj.trace()
    raise TypeError(f"stage schedule must be a Kernel or Schedule, got {obj!r}")


def _stage_rw_params(term: Any) -> tuple[frozenset[str], frozenset[str]]:
    tid = id(term)
    cached = _RW_PARAMS_CACHE.get(tid)
    if cached is not None and cached[0] is term:
        return cached[1], cached[2]
    from loopty.ir.flow import statement_accesses

    reads: set[str] = set()
    writes: set[str] = set()
    param_names = {name for name, _ in term.params}
    for stmt in term.stmts:
        for arr_name, _indices, kind, _inames, _dom in statement_accesses(stmt, term):
            if arr_name not in param_names:
                continue
            if kind in ("write", "acc"):
                writes.add(arr_name)
            if kind != "write":
                reads.add(arr_name)
    r_f, w_f = frozenset(reads), frozenset(writes)
    if len(_RW_PARAMS_CACHE) >= 256:
        _RW_PARAMS_CACHE.clear()
    _RW_PARAMS_CACHE[tid] = (term, r_f, w_f)
    return r_f, w_f


def _normalize_buffer_specs(
    raw: Any, *, allow_nbytes: bool = False
) -> dict[str, BufferSpec]:
    out: dict[str, BufferSpec] = {}
    if raw is None:
        return out
    if isinstance(raw, Mapping):
        for name, spec in raw.items():
            if isinstance(spec, BufferSpec):
                out[name] = spec if spec.name == name else replace(spec, name=name)
            elif (
                allow_nbytes
                and isinstance(spec, numbers.Integral)
                and not isinstance(spec, bool)
            ):
                out[name] = BufferSpec(name=name, nbytes=int(spec))
            elif isinstance(spec, tuple) and len(spec) == 2:
                shape_raw, dtype = spec
                shape = (
                    tuple(shape_raw)
                    if isinstance(shape_raw, tuple | list)
                    else (shape_raw,)
                )
                out[name] = BufferSpec(name=name, shape=shape, dtype=dtype)
            elif spec is None:
                out[name] = BufferSpec(name=name)
            else:
                out[name] = BufferSpec(name=name, dtype=spec)
        return out
    if isinstance(raw, Sequence) and not isinstance(raw, str | bytes):
        for item in raw:
            if isinstance(item, BufferSpec):
                if not item.name:
                    raise ValueError(
                        "BufferSpec passed in a sequence must specify a non-empty name"
                    )
                out[item.name] = item
            elif isinstance(item, str):
                out[item] = BufferSpec(name=item)
            else:
                raise TypeError(f"unsupported buffer spec: {item!r}")
        return out
    raise TypeError(f"expected mapping or sequence of buffer specs, got {raw!r}")


def _shape_text(shape: Sequence[Any]) -> str:
    """A shape as Python writes it."""
    texts = [str(axis) for axis in shape]
    return f"({', '.join(texts)}{',' if len(texts) == 1 else ''})"


def _subst_axis(ax: Any, stage_smap: Mapping[str, str]) -> Any:
    from loopty.ir.compose import rename_expr
    from loopty.pipeline.lengths import parsed, size_names

    if isinstance(ax, str):
        s = ax.strip()
        if s.isdigit():
            return int(s)
        return parsed(stage_smap[s]) if s in stage_smap else ax
    used = size_names(ax) & set(stage_smap)
    return rename_expr(ax, {}, {name: parsed(stage_smap[name]) for name in used})


def _sizes_at(
    stage_smap: Mapping[str, str], sizes: Mapping[str, int]
) -> dict[str, int]:
    """The sizes of a stage where the pipeline has ``sizes``."""
    from loopty.ir.expr import eval_expr
    from loopty.pipeline.lengths import parsed, size_names

    return {
        name: int(eval_expr(parsed(length), dict(sizes)))
        for name, length in stage_smap.items()
        if size_names(length) <= set(sizes)
    }


def _check_pointer(pipeline: Any, buffer: str, lp_arg: Any, stage: Any) -> None:
    """Refuse a stage whose code reads the bytes of ``buffer`` as another type."""
    have = pipeline._buffer_dtypes.get(buffer)
    want = lp_arg.dtype.numpy_dtype
    if have is not None and have != want:
        raise TypeError(
            f"the pipeline stores the buffer {buffer!r} as {have}, and the stage "
            f"{stage.name or _stage_term(stage).name!r} reads it as {want} through "
            f"its argument {lp_arg.name!r}"
        )
