# SPDX-License-Identifier: MIT
"""Size resolution and invocation preparation mixin for :class:`NativeCKernel`."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from functools import partial
from typing import Any

from .binding import (
    _eval_axis_extent,
    _extent_free_names,
    _strides_compatible,
    _unwrap_host_array,
)
from .compiler import _dummy_ptr


class _NativeCInvocationMixin:
    """Size resolution, consistency checking, and C argument preparation."""

    def _actual_axis_extent(
        self,
        pname: str,
        ax_idx: int,
        kwargs: Mapping[str, Any],
        unwrapped: Mapping[str, tuple[Any, Any | None]],
    ) -> int | None:
        if pname in unwrapped:
            arr, off = unwrapped[pname]
        elif pname in kwargs:
            arr, off = _unwrap_host_array(kwargs[pname])
        else:
            return None
        if ax_idx < 0:
            if off is not None:
                return max(0, int(off.shape[0]) - 1)
            return int(arr.shape[0])
        if ax_idx >= len(arr.shape):
            raise ValueError(
                f"argument {pname!r} of {self.name} has ndim="
                f"{len(arr.shape)}, expected at least {ax_idx + 1}"
            )
        return int(arr.shape[ax_idx])

    def _unresolved_sizes_message(self, missing: Sequence[str]) -> str:
        details: list[str] = []
        for sym in missing:
            refs = self._size_expr_refs.get(sym, ())
            if refs:
                where = ", ".join(
                    (
                        f"{pname}.shape[{ax_idx}] (extent `{expr_str}`)"
                        if ax_idx >= 0
                        else f"len({pname}) (extent `{expr_str}`)"
                    )
                    for pname, ax_idx, expr_str in refs
                )
                details.append(f"{sym} appears in {where}")
            else:
                details.append(
                    f"{sym} does not appear in any array parameter extent"
                )
        names_str = ", ".join(missing)
        pass_hint = ", ".join(f"{sym}=..." for sym in missing)
        plural = len(missing) > 1
        noun = "sizes" if plural else "size"
        pronoun = "them" if plural else "it"
        kw_phrase = "keyword arguments" if plural else "a keyword argument"
        return (
            f"cannot infer {noun} {names_str} for {self.name} from array shapes: "
            + "; ".join(details)
            + f". Pass {pronoun} explicitly as {kw_phrase}, e.g. "
            f"{self.name}(..., {pass_hint})."
        )

    def _resolve_inferred_sizes(
        self,
        kwargs: Mapping[str, Any],
        unwrapped: Mapping[str, tuple[Any, Any | None]],
    ) -> dict[str, int]:
        sizes: dict[str, int] = {}

        # 1. Bind explicit size kwargs and explicit integer scalar parameters.
        for sname in self._required_size_params:
            if sname in kwargs:
                sizes[sname] = int(kwargs[sname])
        for pname in self._term_param_names:
            if pname in kwargs and pname not in unwrapped:
                val = kwargs[pname]
                if isinstance(val, int) and not isinstance(val, bool):
                    sizes.setdefault(pname, int(val))
                elif (
                    hasattr(val, "item")
                    and type(val).__module__ == "numpy"
                    and getattr(val, "ndim", 0) == 0
                ):
                    item = val.item()
                    if isinstance(item, int) and not isinstance(item, bool):
                        sizes.setdefault(pname, int(item))

        # 2. Bind direct symbolic extents (`Fin[n]` -> `n = x.shape[0]`).
        for dim_name, (src_param, ax_idx) in self._size_sources.items():
            if dim_name in kwargs:
                sizes[dim_name] = int(kwargs[dim_name])
                continue
            ext = self._actual_axis_extent(src_param, ax_idx, kwargs, unwrapped)
            if ext is not None:
                sizes.setdefault(dim_name, ext)

        # 3. Iteratively solve affine extent equations `sum(c_i * S_i) + b == actual`.
        if self._affine_extents:
            eqs: list[
                tuple[str, int, tuple[tuple[str, int], ...], int, str, int]
            ] = []
            for pname, ax_idx, coeffs, const, expr_str in self._affine_extents:
                actual = self._actual_axis_extent(pname, ax_idx, kwargs, unwrapped)
                if actual is not None:
                    eqs.append((pname, ax_idx, coeffs, const, expr_str, actual))

            progressed = True
            while progressed:
                progressed = False
                for pname, ax_idx, coeffs, const, expr_str, actual in eqs:
                    unknowns: list[tuple[str, int]] = []
                    known_val = const
                    for sym, coeff in coeffs:
                        if sym in sizes:
                            known_val += coeff * sizes[sym]
                        else:
                            unknowns.append((sym, coeff))
                    if len(unknowns) == 1:
                        sym, coeff = unknowns[0]
                        rhs = actual - known_val
                        axis_label = (
                            f"{pname}.shape[{ax_idx}]"
                            if ax_idx >= 0
                            else f"len({pname})"
                        )
                        if rhs % coeff != 0:
                            raise ValueError(
                                f"cannot infer size {sym!r} in {self.name}: "
                                f"{axis_label}={actual} has no integer solution "
                                f"for extent {expr_str!r} "
                                f"({coeff}*{sym} + {known_val} = {actual})"
                            )
                        solved = rhs // coeff
                        if solved < 0:
                            raise ValueError(
                                f"cannot infer size {sym!r} in {self.name}: "
                                f"{axis_label}={actual} implies negative size "
                                f"{sym}={solved} for extent {expr_str!r}"
                            )
                        sizes[sym] = solved
                        progressed = True

            # 4. Verify all fully-determined affine extent equations are consistent.
            for pname, ax_idx, coeffs, const, expr_str, actual in eqs:
                if all(sym in sizes for sym, _coeff in coeffs):
                    expected = const + sum(
                        coeff * sizes[sym] for sym, coeff in coeffs
                    )
                    if expected != actual:
                        axis_label = (
                            f"{pname}.shape[{ax_idx}]"
                            if ax_idx >= 0
                            else f"len({pname})"
                        )
                        bound_desc = ", ".join(
                            f"{sym}={sizes[sym]}" for sym, _coeff in coeffs
                        )
                        raise ValueError(
                            f"extent mismatch in {self.name}: "
                            f"{axis_label}={actual}, expected "
                            f"{expr_str}={expected} ({bound_desc})"
                        )

        # 5. Any remaining unresolved required size symbol -> crisp TypeError.
        missing = [s for s in self._required_size_params if s not in sizes]
        if missing:
            raise TypeError(self._unresolved_sizes_message(missing))

        return sizes

    def _verify_size_consistency(
        self,
        unwrapped: Mapping[str, tuple[Any, Any | None]],
    ) -> None:
        for dim_name, occs in self._size_checks:
            expected: int | None = None
            first_label = ""
            for pname, ax_idx in occs:
                if pname not in unwrapped:
                    continue
                arr, off = unwrapped[pname]
                if ax_idx < 0:
                    if off is not None:
                        ext = max(0, int(off.shape[0]) - 1)
                    else:
                        ext = int(arr.shape[0])
                else:
                    if ax_idx >= len(arr.shape):
                        raise ValueError(
                            f"argument {pname!r} of {self.name} has ndim="
                            f"{len(arr.shape)}, expected at least {ax_idx + 1}"
                        )
                    ext = int(arr.shape[ax_idx])
                if expected is None:
                    expected = ext
                    first_label = f"{pname}.shape[{ax_idx}]"
                elif ext != expected:
                    raise ValueError(
                        f"dimension {dim_name!r} mismatch in {self.name}: "
                        f"{first_label}={expected} != "
                        f"{pname}.shape[{ax_idx}]={ext}"
                    )

    def _prepare_invocation(
        self,
        kwargs: Mapping[str, Any],
        *,
        for_bind: bool = False,
        skip_layout_cache: bool = False,
    ) -> tuple[
        list[Any],
        list[Any],
        list[tuple[Any, ...]],
        tuple[Any, ...] | None,
    ]:
        import numpy as np

        from loopty.backends.call_plan import (
            LayoutEntry,
            array_layout_key,
            check_address_overlap,
            compute_byte_span_rel,
            handle_entry_check_failure,
            run_compiled_entry_check_py,
        )
        from loopty.ir.contract import (
            argument_array,
            disjoint_arguments,
            no_tables,
            scalar_parameters,
            shape_checks,
            stated_shapes,
            stored_number,
            writeable_outputs,
        )

        if self._before_first is not None:
            before, self._before_first = self._before_first, None
            before()
        self._check_names(kwargs)

        # Unwrap host array / Rows / Arr arguments once and construct the
        # pure-value layout key BEFORE running any layout checks!
        unwrapped: dict[str, tuple[Any, Any | None]] = {}
        has_overrides = bool(self._explicit_override_names.intersection(kwargs))
        shape_sig_parts: list[Any] | None = (
            [] if (not has_overrides and not skip_layout_cache) else None
        )

        for pname in self._array_param_order:
            if pname not in kwargs:
                raise TypeError(
                    f"{self.name}() missing required argument {pname!r}"
                )
            val = kwargs[pname]
            arr, off = _unwrap_host_array(val)
            unwrapped[pname] = (arr, off)
            if shape_sig_parts is not None:
                lk = array_layout_key(arr, off, val)
                if lk is None:
                    shape_sig_parts = None
                else:
                    shape_sig_parts.append(lk)

        # Include all scalar parameter types/values that layout checks depend on.
        if shape_sig_parts is not None:
            for kind, _cname, expected_dt, _ic, src_name, _ax, _ct in self._dispatch:
                if kind in (3, 5):
                    if src_name not in kwargs:
                        shape_sig_parts = None
                        break
                    sv = kwargs[src_name]
                    if (
                        kind == 3
                        and expected_dt.kind == "f"
                        and type(sv) in (float, int)
                    ):
                        shape_sig_parts.append(("f", type(sv)))
                    elif kind == 5 and type(sv) in (complex, float, int):
                        shape_sig_parts.append(("c", type(sv)))
                    elif isinstance(sv, (int, bool, np.integer, np.bool_)):
                        shape_sig_parts.append(("i", type(sv), int(sv)))
                    else:
                        shape_sig_parts = None
                        break
            if shape_sig_parts is not None and self._affine_scalar_deps:
                dep_vals = []
                for s in self._affine_scalar_deps:
                    sv = kwargs.get(s)
                    if sv is None or isinstance(sv, (int, bool, np.integer, np.bool_)):
                        dep_vals.append((type(sv), int(sv) if sv is not None else None))
                    else:
                        shape_sig_parts = None
                        break
                if shape_sig_parts is not None:
                    shape_sig_parts.append(tuple(dep_vals))
            if shape_sig_parts is not None and self._const_values:
                shape_sig_parts.append(
                    tuple((k, kwargs.get(k)) for k in sorted(self._const_values))
                )

        # Step 2: Bounded thread-safe multi-slot LRU layout lookup BEFORE layout checks!
        plan = self._call_plan
        shape_sig = tuple(shape_sig_parts) if shape_sig_parts is not None else None
        hit_entry = (
            plan.layout_table.lookup(shape_sig)
            if (shape_sig is not None and not for_bind and not skip_layout_cache)
            else None
        )

        cached_scalars: Mapping[str, Any] | None = None
        sizes_map: dict[str, int]
        if hit_entry is not None:
            cached_scalars = hit_entry.cached_scalars
            sizes_map = dict(hit_entry.sizes)

            # ADDRESS-dependent check on EVERY call (never skipped!)
            buf_arrays_hit = [unwrapped[nm][0] for nm in self._array_param_order]
            ragged_offs_hit = [
                (nm, unwrapped[nm][1])
                for nm in self._array_param_order
                if unwrapped[nm][1] is not None
            ]
            if self._check_contract:
                check_address_overlap(
                    self._array_param_order,
                    buf_arrays_hit,
                    hit_entry.buf_spans,
                    plan.written_indices,
                    ragged_offsets=ragged_offs_hit,
                )

            # VALUE-dependent checks on EVERY call (unless explicitly static & proven!)
            if self._has_contract_checks:
                supplied_hit = self._supplied(kwargs)
                once_ok = True
                if self._contract is not None and self._contract.once:
                    from loopty.ir.contract import axis_extents

                    ext_hit = axis_extents(self._term_params, supplied_hit)
                    assumed_hit, _k = self._contract._assumed(
                        supplied_hit, self._ragged_map, (), sizes_map, ext_hit, False
                    )
                    for nm in self._contract.once:
                        if (
                            nm in supplied_hit
                            and self._contract.properties(nm)
                            and nm not in assumed_hit
                        ):
                            once_ok = False
                            break
                if not once_ok:
                    self._validate_contract(kwargs)
                elif plan._has_active_value_checks:
                    if (
                        hit_entry.direct_buffers_ok
                        and plan._ec_ctypes_fn is not None
                        and not self._offset_to_ragged
                    ):
                        ptrs_hit = [
                            _dummy_ptr(arr.dtype)
                            if sp[0] == 0
                            else int(arr.ctypes.data)
                            for arr, sp in zip(
                                buf_arrays_hit, hit_entry.buf_spans, strict=True
                            )
                        ]
                        rc = run_compiled_entry_check_py(
                            plan._ec_ctypes_fn,
                            ptrs_hit,
                            hit_entry.extents_flat,
                            hit_entry.strides_flat,
                            hit_entry.ec_sizes,
                        )
                        if rc != 0:
                            handle_entry_check_failure(
                                self.name,
                                rc,
                                slow_check=lambda: self._validate_contract(kwargs),
                                buf_names=self._array_param_order,
                                arrays=buf_arrays_hit,
                                written_indices=plan.written_indices,
                            )
                        else:
                            plan._record_value_check_runs()
                    else:
                        self._validate_contract(kwargs)
            self._last_shape_plan = hit_entry
            plan._last_entry = hit_entry
        else:
            # Layout MISS (or bind / overrides): run FULL slow reference validation!
            # Any failure raises before inserting into layout_table or touching C.
            no_tables(kwargs)
            if self._has_contract_checks:
                self._validate_contract(kwargs)
            elif self._check_contract:
                supplied_miss = self._supplied(kwargs)
                buf_only = {
                    nm: unwrapped[nm][0] for nm in self._array_param_order
                }
                disjoint_arguments(buf_only, self._written_names)
                writeable_outputs(self._term_params, buf_only, self._written_names)
                if self._term_params:
                    scalar_parameters(self._term_params, supplied_miss)
            if not has_overrides:
                self._verify_size_consistency(unwrapped)
            sizes_map = self._resolve_inferred_sizes(kwargs, unwrapped)
            supplied = self._supplied(kwargs)
            if self._const_values:
                stated_shapes(self._term_params, supplied, self._const_values)
            shape_checks(self._term_params, supplied, sizes_map)

            if self._size_conditions:
                from loopty.ir.contract import resolve_sizes
                from loopty.ir.size_conditions import check_size_conditions

                cond_sizes = dict(resolve_sizes(self._term_params, kwargs))
                cond_sizes.update(sizes_map)
                check_size_conditions(
                    self.name,
                    self._size_conditions,
                    cond_sizes,
                )

        if self._bounds_checker is not None and not for_bind:
            self._bounds_checker.check(self._supplied(kwargs), sizes_map)

        c_args: list[Any] = []
        keepalive: list[Any] = []
        bound_arrays: dict[str, Any] = {}
        bound_buffers: list[tuple[Any, ...]] = []
        new_cached_scalars: dict[str, Any] | None = (
            {}
            if (shape_sig is not None and cached_scalars is None and not for_bind)
            else None
        )
        direct_buffers_ok = True
        buf_arrays_ordered: list[Any] = []
        buf_spans_ordered: list[tuple[int, int, int]] = []
        buf_ptrs_ordered: list[int] = []
        dummy_ptrs_ordered: list[int] = []
        i64_vals: list[int] = []
        f64_vals: list[float] = []

        for (
            kind,
            cname,
            expected_dt,
            is_const,
            src_name,
            ax_idx,
            ctype,
        ) in self._dispatch:
            if kind == 0:
                arr, _off = unwrapped[src_name]
                axes = self._stride_axes_by_array.get(src_name, {})
                if not (
                    type(arr) is np.ndarray
                    and arr.dtype == expected_dt
                    and (is_const or arr.flags.writeable)
                    and _strides_compatible(arr, axes)
                ):
                    direct_buffers_ok = False
                    arr = argument_array(
                        self.name, src_name, arr, expected_dt,
                        written=not is_const,
                        in_place=partial(_strides_compatible, stride_axes=axes),
                        held=for_bind,
                    )
                    keepalive.append(arr)
                bound_arrays[src_name] = arr
                if for_bind and arr.size > 0:
                    keepalive.append(arr)
                    bound_buffers.append(
                        (
                            arr,
                            int(arr.ctypes.data),
                            arr.shape,
                            arr.strides,
                            arr.dtype,
                            bool(arr.flags.writeable),
                            bool(arr.flags.writeable and arr.flags.c_contiguous),
                        )
                    )
                dptr = _dummy_ptr(expected_dt)
                dummy_ptrs_ordered.append(dptr)
                span = compute_byte_span_rel(arr.shape, arr.strides, arr.itemsize)
                ptr = dptr if span[0] == 0 else int(arr.ctypes.data)
                c_args.append(ptr)
                buf_arrays_ordered.append(arr)
                buf_spans_ordered.append(span)
                buf_ptrs_ordered.append(ptr)
            elif kind == 1:
                direct_buffers_ok = False
                if cname in kwargs:
                    off_arr = kwargs[cname]
                else:
                    _vals, off_arr = unwrapped[src_name]
                    if off_arr is None:
                        raise TypeError(
                            f"ragged parameter {src_name!r} of {self.name} expects "
                            f"loopty.Rows/Arr or explicit {cname!r}"
                        )
                if (
                    not isinstance(off_arr, np.ndarray)
                    or off_arr.dtype != expected_dt
                    or not off_arr.flags.c_contiguous
                ):
                    label = cname if cname in kwargs else f"{src_name}.offsets"
                    off_arr = argument_array(
                        self.name, label, off_arr, expected_dt,
                        written=False, held=for_bind,
                    )
                    keepalive.append(off_arr)
                if for_bind and off_arr.size > 0:
                    keepalive.append(off_arr)
                    bound_buffers.append(
                        (
                            off_arr,
                            int(off_arr.ctypes.data),
                            off_arr.shape,
                            off_arr.strides,
                            off_arr.dtype,
                            bool(off_arr.flags.writeable),
                            bool(
                                off_arr.flags.writeable and off_arr.flags.c_contiguous
                            ),
                        )
                    )
                ptr = (
                    _dummy_ptr(expected_dt)
                    if off_arr.size == 0
                    else int(off_arr.ctypes.data)
                )
                c_args.append(ptr)
            elif kind == 2:
                if cached_scalars is not None and cname in cached_scalars:
                    cval = cached_scalars[cname]
                    c_args.append(cval)
                    i64_vals.append(int(sizes_map[cname]))
                else:
                    sz = sizes_map[cname]
                    cval = ctype(sz)
                    if new_cached_scalars is not None:
                        new_cached_scalars[cname] = cval
                    c_args.append(cval)
                    i64_vals.append(int(sz))
            elif kind == 4:
                if cached_scalars is not None and cname in cached_scalars:
                    cval = cached_scalars[cname]
                    c_args.append(cval)
                    i64_vals.append(int(cval.value))
                else:
                    if cname in kwargs:
                        st_val = int(kwargs[cname])
                    else:
                        arr_s = bound_arrays[src_name]
                        if arr_s.size == 0 or arr_s.flags.c_contiguous:
                            st_val = int(math.prod(arr_s.shape[ax_idx + 1 :]))
                        else:
                            st_val = int(arr_s.strides[ax_idx]) // int(arr_s.itemsize)
                    cval = ctype(st_val)
                    if new_cached_scalars is not None:
                        new_cached_scalars[cname] = cval
                    c_args.append(cval)
                    i64_vals.append(int(st_val))
            elif kind == 5:
                if src_name not in kwargs:
                    raise TypeError(
                        f"{self.name}() missing required argument {src_name!r}"
                    )
                cpx_val = complex(kwargs[src_name])
                c_args.append(ctype(cpx_val.real))
                c_args.append(ctype(cpx_val.imag))
                f64_vals.extend((float(cpx_val.real), float(cpx_val.imag)))
            elif kind == 6:
                direct_buffers_ok = False
                if cname in kwargs:
                    tmp_arr = kwargs[cname]
                    if (
                        not isinstance(tmp_arr, np.ndarray)
                        or tmp_arr.dtype != expected_dt
                        or not tmp_arr.flags.c_contiguous
                    ):
                        raise ValueError(
                            f"temporary buffer {cname!r} of {self.name} must be a "
                            f"C-contiguous {expected_dt} ndarray"
                        )
                else:
                    axis_exprs, _tdt = self._heap_temps[cname]
                    missing_temp = sorted(
                        {
                            sym
                            for ax in axis_exprs
                            for sym in _extent_free_names(ax)
                            if sym not in sizes_map
                        }
                    )
                    if missing_temp:
                        raise TypeError(
                            self._unresolved_sizes_message(missing_temp)
                        )
                    tshape = tuple(
                        _eval_axis_extent(ax, sizes_map) for ax in axis_exprs
                    )
                    tmp_arr = self._scratch_pool.get(cname, tshape, expected_dt)
                bound_arrays[cname] = tmp_arr
                keepalive.append(tmp_arr)
                ptr = (
                    _dummy_ptr(expected_dt)
                    if tmp_arr.size == 0
                    else int(tmp_arr.ctypes.data)
                )
                c_args.append(ptr)
            else:
                if src_name not in kwargs:
                    raise TypeError(
                        f"{self.name}() missing required argument {src_name!r}"
                    )
                scalar_val = kwargs[src_name]
                if expected_dt.kind in ("i", "u"):
                    whole = stored_number(src_name, scalar_val, expected_dt)
                    c_args.append(ctype(whole))
                    i64_vals.append(int(whole))
                elif expected_dt.kind == "b":
                    bval = bool(scalar_val)
                    c_args.append(ctype(bval))
                    i64_vals.append(1 if bval else 0)
                else:
                    fval = float(scalar_val)
                    c_args.append(ctype(fval))
                    f64_vals.append(fval)

        # On a miss, also run compiled entry-check if available (fail-closed!),
        # then insert pure-value LayoutEntry into bounded LRU table.
        if new_cached_scalars is not None and shape_sig is not None:
            art = plan.entry_check_artifact
            extents_flat = tuple(
                int(d) for arr in buf_arrays_ordered for d in arr.shape
            )
            strides_flat = tuple(
                int(s) for arr in buf_arrays_ordered for s in arr.strides
            )
            ec_sizes = (
                tuple(int(sizes_map.get(nm, 0)) for nm in art.size_scalar_names)
                if art is not None
                else ()
            )
            if (
                plan._ec_ctypes_fn is not None
                and direct_buffers_ok
                and art is not None
                and len(extents_flat) == sum(art.buffer_ranks)
                and self._check_contract
            ):
                rc = run_compiled_entry_check_py(
                    plan._ec_ctypes_fn,
                    buf_ptrs_ordered,
                    extents_flat,
                    strides_flat,
                    ec_sizes,
                )
                if rc != 0:
                    handle_entry_check_failure(
                        self.name,
                        rc,
                        slow_check=lambda: None,
                        buf_names=self._array_param_order,
                        arrays=buf_arrays_ordered,
                        written_indices=plan.written_indices,
                    )
            new_entry = LayoutEntry(
                key=shape_sig,
                sizes=dict(sizes_map),
                cached_scalars=new_cached_scalars,
                buf_spans=tuple(buf_spans_ordered),
                direct_buffers_ok=direct_buffers_ok,
                extents_flat=extents_flat,
                strides_flat=strides_flat,
                ec_sizes=ec_sizes,
                i64_base=tuple(i64_vals),
                f64_base=tuple(f64_vals),
            )
            plan.layout_table.store(shape_sig, new_entry)
            plan._last_entry = new_entry
            self._last_shape_plan = new_entry
            if direct_buffers_ok:
                key_scalar_vals = tuple(
                    int(kwargs[nm]) if nm in kwargs else int(sizes_map[nm])
                    for nm in plan._key_scalar_order
                )
                plan.register_fast_layout(
                    new_entry,
                    buf_arrays_ordered,
                    key_scalar_vals,
                    dummy_ptrs_ordered,
                )

        bind_meta: tuple[Any, ...] | None = (
            (
                direct_buffers_ok,
                tuple(buf_arrays_ordered),
                tuple(dummy_ptrs_ordered),
                tuple(i64_vals),
                tuple(f64_vals),
                dict(sizes_map),
            )
            if for_bind
            else None
        )

        return c_args, keepalive, bound_buffers, bind_meta
