# SPDX-License-Identifier: MIT
"""Shared ``CallPlan`` adapter for :class:`~loopty.backends.c_cache.CachedLIRCKernel`.

Provides full ``compiled()`` contract parity, multi-slot layout lookup before
layout checks, compiled entry-check execution (fail-closed on disagreement),
and ``bind()`` with zero-copy same-layout buffer swaps for the zero-``loopy``
LIR C99 route.

Design invariants:
- **Zero ``loopy`` imports** anywhere in this module.
- **Zero eager ``islpy`` or ``loopty.schedule`` imports**.
"""

from __future__ import annotations

import ctypes
from collections.abc import Mapping, Sequence
from typing import Any

from loopty.backends._fast_dispatch import (
    FAST_DISPATCH_EC_BASE,
    FAST_DISPATCH_POSSIBLE_OVERLAP,
)
from loopty.backends.call_plan import (
    BoundCallPlan,
    CallPlan,
    LayoutEntry,
    array_layout_key,
    check_address_overlap,
    compute_byte_span_rel,
    handle_entry_check_failure,
    run_compiled_entry_check_py,
)

__all__ = [
    "bind_lir_kernel",
    "execute_lir_kernel",
    "validate_lir_buffer_shapes_fallback",
]


def _eval_lir_dim_expr(dim_expr: Any, sizes: Mapping[str, int]) -> int | None:
    """Evaluate an LIR axis extent expression under ``sizes``, or ``None``."""
    if isinstance(dim_expr, bool):
        return None
    if isinstance(dim_expr, int):
        return int(dim_expr)
    cls_name = type(dim_expr).__name__
    if cls_name == "LIRConst":
        val = getattr(dim_expr, "value", None)
        if isinstance(val, int) and not isinstance(val, bool):
            return int(val)
        return None
    if cls_name == "LIRVar":
        nm = getattr(dim_expr, "name", None)
        if isinstance(nm, str) and nm in sizes:
            return int(sizes[nm])
        return None
    if cls_name == "LIRUnary":
        op = getattr(dim_expr, "op", None)
        v = _eval_lir_dim_expr(getattr(dim_expr, "operand", None), sizes)
        if v is not None and op == "-":
            return -v
        return None
    if cls_name == "LIRBinary":
        op = getattr(dim_expr, "op", None)
        lv = _eval_lir_dim_expr(getattr(dim_expr, "left", None), sizes)
        rv = _eval_lir_dim_expr(getattr(dim_expr, "right", None), sizes)
        if lv is None or rv is None:
            return None
        if op == "+":
            return lv + rv
        if op == "-":
            return lv - rv
        if op == "*":
            return lv * rv
        if op == "//" and rv != 0:
            return lv // rv
        if op == "%" and rv != 0:
            return lv % rv
        if op == "min":
            return min(lv, rv)
        if op == "max":
            return max(lv, rv)
        return None
    return None


def validate_lir_buffer_shapes_fallback(
    kernel_name: str,
    lir_params: Sequence[Any],
    unwrapped: Mapping[str, Any],
    sizes: Mapping[str, int],
) -> None:
    """Strict rank and per-axis shape validation for LIR buffer parameters."""
    # Prefer PR #1008's shared helper when present, with identical fallback.
    try:
        from loopty.ir._lir_shapes import (
            validate_lir_buffer_shapes,  # type: ignore[import-not-found]
        )
    except ImportError:
        validate_lir_buffer_shapes = None
    if validate_lir_buffer_shapes is not None:
        validate_lir_buffer_shapes(kernel_name, lir_params, unwrapped, sizes)
        return

    for sname, sval in sizes.items():
        if sval < 0:
            raise ValueError(f"{kernel_name}(): inferred negative size {sname}={sval}")

    for p in lir_params:
        if not p.is_buffer or p.name not in unwrapped:
            continue
        arr = unwrapped[p.name]
        shape = getattr(arr, "shape", None)
        if shape is None:
            continue
        declared = getattr(p, "shape", ()) or ()
        if declared and len(shape) != len(declared):
            raise ValueError(
                f"shape mismatch in {kernel_name}(): argument {p.name!r} has "
                f"{len(shape)} axes {tuple(shape)}, expected {len(declared)}"
            )
        for ax, dim_expr in enumerate(declared):
            actual = int(shape[ax])
            expected = _eval_lir_dim_expr(dim_expr, sizes)
            if expected is not None and actual != expected:
                raise ValueError(
                    f"shape mismatch in {kernel_name}(): argument {p.name!r} has "
                    f"extent {actual} along axis {ax}, expected {expected}"
                )


def _extract_outputs_from_args(
    kernel: Any,
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
) -> dict[str, Any]:
    outputs: dict[str, Any] = {}
    n_pos = len(args)
    for pname, pos in kernel._written_user_positions:
        if pos < n_pos:
            outputs[pname] = args[pos]
        else:
            outputs[pname] = kwargs[pname]
    return outputs


def _once_tokens_for(
    contract: Any,
    unwrapped: Mapping[str, Any],
) -> tuple[tuple[str, Any], ...]:
    if contract is None or not contract.once:
        return ()
    from loopty.backends.device_contract import (
        _CHECK_CACHE_LOCK,
        _owner_of,
        _token_for_owner,
    )

    tokens: list[tuple[str, Any]] = []
    with _CHECK_CACHE_LOCK:
        for nm in sorted(contract.once):
            if contract.properties(nm) and nm in unwrapped:
                tok = _token_for_owner(_owner_of(unwrapped[nm]), create=True)
                tokens.append((nm, tok))
    return tuple(tokens)


def _all_once_buffers_proven(
    contract: Any,
    term_params: Mapping[str, Any],
    supplied: Mapping[str, Any],
    sizes: Mapping[str, int],
) -> bool:
    if contract is None or not contract.once:
        return True
    from loopty.ir.contract import axis_extents

    extents = axis_extents(term_params, supplied)
    assumed, _keys = contract._assumed(supplied, {}, (), sizes, extents, False)
    for nm in contract.once:
        if nm in supplied and contract.properties(nm) and nm not in assumed:
            return False
    return True


def _run_slow_lir_validation(
    kernel: Any,
    unwrapped: Mapping[str, Any],
    *,
    for_bind: bool,
) -> tuple[
    dict[str, int],
    list[Any],
    list[Any],
    dict[str, Any],
    list[Any],
    list[tuple[int, int, int]],
    list[int],
    list[int],
    list[int],
    list[float],
    bool,
]:
    """Full reference slow validation matching ``compiled()`` 100%."""
    import numpy as np

    from loopty.backends.c_cache import _dummy_ptr, _solve_symbolic_sizes_from_shapes
    from loopty.ir.contract import (
        argument_array,
        disjoint_arguments,
        no_tables,
        resolve_sizes,
        shape_checks,
        stated_shapes,
        stored_number,
        writeable_outputs,
    )

    no_tables(unwrapped)
    for cname, cval in kernel._const_values.items():
        if cname in unwrapped and unwrapped[cname] != cval:
            raise TypeError(
                f"{kernel.name} was compiled with {cname}={cval!r}, "
                f"got {unwrapped[cname]!r}"
            )

    # 1. Full CallContract check (disjointness, shapes, Fin/Nat/Int/Bool/Distinct,
    #    scalar sorts, writeable outputs) whenever term_params exist.
    supplied: dict[str, Any] = {}
    if kernel._term_params:
        supplied = {
            pname: unwrapped[pname]
            for pname in kernel._term_params
            if pname in unwrapped
        }
        if kernel._contract is not None:
            kernel._contract.check(
                kernel._term_params,
                supplied,
                {},
                kernel._written_names,
            )
        else:
            disjoint_arguments(supplied, kernel._written_names)
            writeable_outputs(kernel._term_params, supplied, kernel._written_names)

    # 2. Solve symbolic sizes and validate LIR + Term shapes strictly.
    sizes = _solve_symbolic_sizes_from_shapes(kernel.lir_kernel.params, unwrapped)
    if kernel._term_params:
        t_sizes = resolve_sizes(kernel._term_params, supplied)
        for k, v in t_sizes.items():
            sizes.setdefault(k, v)
    validate_lir_buffer_shapes_fallback(
        kernel.name, kernel.lir_kernel.params, unwrapped, sizes
    )
    if kernel._term_params:
        if kernel._const_values:
            stated_shapes(kernel._term_params, supplied, kernel._const_values)
        shape_checks(kernel._term_params, supplied, sizes)
    if kernel._size_conditions:
        from loopty.ir.size_conditions import check_size_conditions

        check_size_conditions(kernel.name, kernel._size_conditions, sizes)

    # 3. For standalone LIRKernel/LIRSchedule without term_params, still enforce
    #    memory disjointness across all buffer arguments!
    if not kernel._term_params:
        buf_map = {
            pname: unwrapped[pname]
            for pname, is_buf, _dt, _ct, _ro in kernel._param_meta
            if is_buf and pname in unwrapped
        }
        disjoint_arguments(buf_map, kernel._written_names)

    # 4. Validate and marshal every C parameter (buffers & scalars).
    c_args: list[Any] = []
    keepalive: list[Any] = []
    outputs: dict[str, Any] = {}
    buf_arrays: list[Any] = []
    buf_spans: list[tuple[int, int, int]] = []
    buf_ptrs: list[int] = []
    dummy_ptrs: list[int] = []
    i64_vals: list[int] = []
    f64_vals: list[float] = []
    direct_ok = True

    for pname, is_buf, np_dt, ctype, readonly in kernel._param_meta:
        if is_buf:
            if pname not in unwrapped:
                raise TypeError(
                    f"{kernel.name}() missing required buffer argument {pname!r}"
                )
            raw_arr = unwrapped[pname]
            want_dt = np.dtype(np_dt)
            written = (not readonly) or (pname in kernel._written_names)
            if (
                type(raw_arr) is np.ndarray
                and raw_arr.dtype == want_dt
                and raw_arr.flags.c_contiguous
                and (not written or raw_arr.flags.writeable)
            ):
                arr = raw_arr
            else:
                direct_ok = False
                arr = argument_array(
                    kernel.name,
                    pname,
                    raw_arr,
                    want_dt,
                    written=written,
                    held=for_bind,
                )
                keepalive.append(arr)
            dptr = _dummy_ptr(np_dt)
            dummy_ptrs.append(dptr)
            span = compute_byte_span_rel(arr.shape, arr.strides, arr.itemsize)
            ptr = dptr if span[0] == 0 else int(arr.ctypes.data)
            c_args.append(ctypes.c_void_p(ptr))
            buf_arrays.append(arr)
            buf_spans.append(span)
            buf_ptrs.append(ptr)
            if written:
                outputs[pname] = arr
        else:
            if pname in unwrapped:
                val = unwrapped[pname]
            elif pname in sizes:
                val = sizes[pname]
            else:
                raise TypeError(
                    f"{kernel.name}() missing required scalar argument {pname!r}"
                )
            if np_dt in ("complex64", "complex128"):
                cval = complex(val)
                c_args.extend((ctype(cval.real), ctype(cval.imag)))
                f64_vals.extend((float(cval.real), float(cval.imag)))
            elif np_dt == "bool":
                bval = bool(val)
                c_args.append(ctype(bval))
                i64_vals.append(1 if bval else 0)
            elif np_dt.startswith(("int", "uint")):
                whole = int(stored_number(pname, val, np.dtype(np_dt)))
                c_args.append(ctype(whole))
                i64_vals.append(whole)
            else:
                fval = float(val)
                c_args.append(ctype(fval))
                f64_vals.append(fval)

    return (
        sizes,
        c_args,
        keepalive,
        outputs,
        buf_arrays,
        buf_spans,
        buf_ptrs,
        dummy_ptrs,
        i64_vals,
        f64_vals,
        direct_ok,
    )


def _build_lir_layout_key(
    kernel: Any,
    unwrapped: Mapping[str, Any],
) -> tuple[Any, ...] | None:
    """Build pure-value layout key BEFORE any layout check (zero array refs)."""
    import numpy as np

    parts: list[Any] = []
    for pname, is_buf, np_dt, _ct, _ro in kernel._param_meta:
        if is_buf:
            val = unwrapped.get(pname)
            if val is None:
                return None
            k = array_layout_key(val)
            if k is None:
                return None
            parts.append(k)
        else:
            if pname in unwrapped:
                val = unwrapped[pname]
                if np_dt in ("float32", "float64") and type(val) in (float, int):
                    # Real scalar: type alone determines layout validity.
                    parts.append(("f", type(val)))
                elif np_dt in ("complex64", "complex128") and type(val) in (
                    complex,
                    float,
                    int,
                ):
                    parts.append(("c", type(val)))
                elif isinstance(val, (int, bool, np.integer, np.bool_)):
                    parts.append(("i", type(val), int(val)))
                else:
                    return None
            else:
                parts.append(("inferred",))
    if kernel._const_values:
        parts.append(tuple((k, unwrapped.get(k)) for k in sorted(kernel._const_values)))
    return tuple(parts)


def execute_lir_kernel(
    kernel: Any,
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
    *,
    fast_rc: int | None = None,
) -> dict[str, Any]:
    """Execute a :class:`CachedLIRCKernel` through its shared :class:`CallPlan`."""
    import numpy as np

    plan: CallPlan = kernel._call_plan

    # 1. C Py_buffer fast path (known layout, ~3-4 us for 10 arrays!)
    if fast_rc is None:
        fast_rc = plan.try_fast_call(args, kwargs)
    if fast_rc >= 0:
        return _extract_outputs_from_args(kernel, args, kwargs)

    bound = kernel._bind_args(args, kwargs)
    unwrapped: dict[str, Any] = {}
    for k, v in bound.items():
        if hasattr(v, "numpy") and callable(v.numpy) and not isinstance(v, np.ndarray):
            unwrapped[k] = v.numpy()
        else:
            unwrapped[k] = v

    # Handle compiled entry-check failure from fast path (fail-closed!)
    if fast_rc <= FAST_DISPATCH_EC_BASE:
        ec_code = -(fast_rc - FAST_DISPATCH_EC_BASE)
        buf_list = [unwrapped.get(nm) for nm in plan.buffer_names]
        handle_entry_check_failure(
            kernel.name,
            ec_code,
            slow_check=lambda: _run_slow_lir_validation(
                kernel, unwrapped, for_bind=False
            ),
            buf_names=plan.buffer_names,
            arrays=buf_list,
            written_indices=plan.written_indices,
        )

    # 2. Pure-Python layout lookup BEFORE layout checks!
    layout_key = (
        None
        if fast_rc == FAST_DISPATCH_POSSIBLE_OVERLAP
        else _build_lir_layout_key(kernel, unwrapped)
    )
    entry = plan.layout_table.lookup(layout_key) if layout_key is not None else None

    if entry is not None and entry.direct_buffers_ok:
        # Layout HIT! Skip symbolic size solving, shape checks, size conditions.
        buf_arrays = [unwrapped[nm] for nm in plan.buffer_names]
        # Address-dependent check on EVERY call (with exact interleaved fallback)
        check_address_overlap(
            plan.buffer_names,
            buf_arrays,
            entry.buf_spans,
            plan.written_indices,
        )
        # Value-dependent checks on EVERY call (respecting explicit static/once tokens)
        supplied = {
            pname: unwrapped[pname]
            for pname in kernel._term_params
            if pname in unwrapped
        }
        once_ok = _all_once_buffers_proven(
            kernel._contract, kernel._term_params, supplied, entry.sizes
        )
        if not once_ok:
            # Unproven static_inputs buffer -> run slow check to validate & remember!
            kernel._contract.check(
                kernel._term_params, supplied, {}, kernel._written_names
            )
        elif plan._has_active_value_checks:
            if plan._ec_ctypes_fn is not None:
                from loopty.backends.c_cache import _dummy_ptr

                ptrs = [
                    _dummy_ptr(dt) if sp[0] == 0 else int(arr.ctypes.data)
                    for arr, sp, dt in zip(
                        buf_arrays,
                        entry.buf_spans,
                        kernel._buf_dtypes,
                        strict=True,
                    )
                ]
                rc = run_compiled_entry_check_py(
                    plan._ec_ctypes_fn,
                    ptrs,
                    entry.extents_flat,
                    entry.strides_flat,
                    entry.ec_sizes,
                )
                if rc != 0:
                    handle_entry_check_failure(
                        kernel.name,
                        rc,
                        slow_check=lambda: _run_slow_lir_validation(
                            kernel, unwrapped, for_bind=False
                        ),
                        buf_names=plan.buffer_names,
                        arrays=buf_arrays,
                        written_indices=plan.written_indices,
                    )
                else:
                    plan._record_value_check_runs()
            elif kernel._contract is not None:
                kernel._contract.check(
                    kernel._term_params, supplied, {}, kernel._written_names
                )

        # Assemble C args from cached scalars + fresh buffer pointers
        from loopty.backends.c_cache import _dummy_ptr

        c_args: list[Any] = []
        outputs: dict[str, Any] = {}
        b_idx = 0
        for pname, is_buf, np_dt, ctype, readonly in kernel._param_meta:
            if is_buf:
                arr = buf_arrays[b_idx]
                ptr = (
                    _dummy_ptr(np_dt)
                    if entry.buf_spans[b_idx][0] == 0
                    else int(arr.ctypes.data)
                )
                c_args.append(ctypes.c_void_p(ptr))
                if (not readonly) or (pname in kernel._written_names):
                    outputs[pname] = arr
                b_idx += 1
            elif pname in unwrapped:
                val = unwrapped[pname]
                if np_dt in ("complex64", "complex128"):
                    cval = complex(val)
                    c_args.extend((ctype(cval.real), ctype(cval.imag)))
                elif np_dt == "bool":
                    c_args.append(ctype(bool(val)))
                elif np_dt.startswith(("int", "uint")):
                    c_args.append(ctype(int(val)))
                else:
                    c_args.append(ctype(float(val)))
            else:
                c_args.append(entry.cached_scalars[pname])
        kernel._c_fn(*c_args)
        plan._last_entry = entry
        return outputs

    # 3. Layout MISS (or possible-overlap disambiguation / non-direct buffer):
    #    Run FULL slow validation. On ANY failure, no table entry is inserted
    #    and no array is written!
    (
        sizes,
        c_args,
        _keepalive,
        outputs,
        buf_arrays,
        buf_spans,
        buf_ptrs,
        dummy_ptrs,
        i64_vals,
        f64_vals,
        direct_ok,
    ) = _run_slow_lir_validation(kernel, unwrapped, for_bind=False)

    # Also verify compiled entry-check agrees with slow check (fail-closed!)
    art = plan.entry_check_artifact
    extents_flat = tuple(int(d) for arr in buf_arrays for d in arr.shape)
    strides_flat = tuple(int(s) for arr in buf_arrays for s in arr.strides)
    ec_sizes = (
        tuple(int(sizes.get(nm, 0)) for nm in art.size_scalar_names)
        if art is not None
        else ()
    )
    if (
        plan._ec_ctypes_fn is not None
        and direct_ok
        and art is not None
        and len(extents_flat) == sum(art.buffer_ranks)
    ):
        rc = run_compiled_entry_check_py(
            plan._ec_ctypes_fn, buf_ptrs, extents_flat, strides_flat, ec_sizes
        )
        if rc != 0:
            handle_entry_check_failure(
                kernel.name,
                rc,
                slow_check=lambda: None,  # Slow check ALREADY succeeded -> fail-closed!
                buf_names=plan.buffer_names,
                arrays=buf_arrays,
                written_indices=plan.written_indices,
            )

    # Store validated pure-value LayoutEntry ONLY after ALL checks succeeded!
    if layout_key is not None and direct_ok:
        cached_scalars: dict[str, Any] = {}
        for pname, is_buf, np_dt, ctype, _ro in kernel._param_meta:
            if not is_buf and pname in sizes and np_dt.startswith(("int", "uint")):
                cached_scalars[pname] = ctype(int(sizes[pname]))
        new_entry = LayoutEntry(
            key=layout_key,
            sizes=dict(sizes),
            cached_scalars=cached_scalars,
            buf_spans=tuple(buf_spans),
            direct_buffers_ok=True,
            extents_flat=extents_flat,
            strides_flat=strides_flat,
            ec_sizes=ec_sizes,
            i64_base=tuple(i64_vals),
            f64_base=tuple(f64_vals),
        )
        plan.layout_table.store(layout_key, new_entry)
        plan._last_entry = new_entry
        key_scalar_vals = tuple(
            int(unwrapped[nm]) if nm in unwrapped else int(sizes[nm])
            for nm in plan._key_scalar_order
        )
        plan.register_fast_layout(new_entry, buf_arrays, key_scalar_vals, dummy_ptrs)

    kernel._c_fn(*c_args)
    return outputs


def bind_lir_kernel(
    kernel: Any,
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
) -> BoundCallPlan:
    """Bind fixed host arrays to a :class:`CachedLIRCKernel` (zero-copy)."""
    import numpy as np

    bound = kernel._bind_args(args, kwargs)
    unwrapped: dict[str, Any] = {}
    for k, v in bound.items():
        if hasattr(v, "numpy") and callable(v.numpy) and not isinstance(v, np.ndarray):
            unwrapped[k] = v.numpy()
        else:
            unwrapped[k] = v

    (
        sizes,
        c_args,
        keepalive,
        _outputs,
        buf_arrays,
        _buf_spans,
        buf_ptrs,
        dummy_ptrs,
        i64_vals,
        f64_vals,
        _direct_ok,
    ) = _run_slow_lir_validation(kernel, unwrapped, for_bind=True)

    plan: CallPlan = kernel._call_plan
    art = plan.entry_check_artifact
    extents_flat = tuple(int(d) for arr in buf_arrays for d in arr.shape)
    strides_flat = tuple(int(s) for arr in buf_arrays for s in arr.strides)
    ec_sizes = (
        tuple(int(sizes.get(nm, 0)) for nm in art.size_scalar_names)
        if art is not None
        else ()
    )
    if (
        plan._ec_ctypes_fn is not None
        and art is not None
        and len(extents_flat) == sum(art.buffer_ranks)
    ):
        rc = run_compiled_entry_check_py(
            plan._ec_ctypes_fn, buf_ptrs, extents_flat, strides_flat, ec_sizes
        )
        if rc != 0:
            handle_entry_check_failure(
                kernel.name,
                rc,
                slow_check=lambda: None,
                buf_names=plan.buffer_names,
                arrays=buf_arrays,
                written_indices=plan.written_indices,
            )

    scalar_snapshot = {
        k: v for k, v in unwrapped.items() if k not in set(plan.buffer_names)
    }

    def _slow_validator(buf_map: Mapping[str, Any]) -> None:
        merged = {**scalar_snapshot, **buf_map}
        _run_slow_lir_validation(kernel, merged, for_bind=True)

    once_tokens = _once_tokens_for(kernel._contract, unwrapped)

    return BoundCallPlan(
        kernel=kernel,
        call_plan=plan,
        lib=kernel._shared.lib,
        c_fn=kernel._c_fn,
        buf_names=plan.buffer_names,
        bound_arrays=tuple(buf_arrays),
        written_names=kernel._written_names,
        c_args=tuple(c_args),
        keepalive=tuple(buf_arrays) + tuple(keepalive),
        i64_args=tuple(i64_vals),
        f64_args=tuple(f64_vals),
        dummy_ptrs=tuple(dummy_ptrs),
        extents_flat=extents_flat,
        strides_flat=strides_flat,
        ec_sizes=ec_sizes,
        has_value_checks=plan._has_active_value_checks,
        return_outputs=True,
        slow_validator=_slow_validator,
        once_tokens=once_tokens,
    )
