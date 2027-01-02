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
import time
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
    "_CachedCKernelMixin",
    "_build_term_contract",
    "bind_lir_kernel",
    "execute_lir_kernel",
    "validate_lir_buffer_shapes_fallback",
]


def validate_lir_buffer_shapes_fallback(
    kernel_name: str,
    lir_params: Sequence[Any],
    unwrapped: Mapping[str, Any],
    sizes: Mapping[str, int],
    *,
    ragged_buffers: Sequence[str] | frozenset[str] = (),
) -> None:
    """Strict rank and per-axis shape validation for LIR buffer parameters."""
    from loopty.ir._lir_shapes import validate_lir_buffer_shapes

    validate_lir_buffer_shapes(
        kernel_name, lir_params, unwrapped, sizes, ragged_buffers=ragged_buffers
    )


def _prepare_lir_call_args(
    kernel: Any,
    bound: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Unpack ``bound`` arguments into ``(contract_supplied, unwrapped)``.

    Preserves ``Rows`` and ragged ``Arr`` wrappers in ``contract_supplied`` so
    ``CallContract`` validates monotonic offsets, sibling/explicit offsets,
    offset aliasing, and ``Fin``/``Nat`` value bounds, while unpacking flat 1D
    value arrays and synthetic ``off_*`` offset buffers into ``unwrapped`` for
    LIR C99 dispatch.
    """
    import numpy as np

    ragged_offsets_map: Mapping[str, str] = (
        getattr(kernel, "_ragged_offsets_map", None) or {}
    )
    term_params = getattr(kernel, "_term_params", None) or {}
    contract_supplied: dict[str, Any] = {}
    unwrapped: dict[str, Any] = {}

    for k, v in bound.items():
        if (
            type(v).__name__ == "Rows"
            and hasattr(v, "values")
            and hasattr(v, "offsets")
        ):
            contract_supplied[k] = v
            unwrapped[k] = v.values
            off_name = ragged_offsets_map.get(k)
            if (
                off_name is not None
                and off_name not in bound
                and off_name not in unwrapped
            ):
                unwrapped[off_name] = v.offsets
        elif (
            getattr(v, "is_ragged", False)
            and hasattr(v, "_values")
            and hasattr(v, "offsets")
        ):
            contract_supplied[k] = v
            unwrapped[k] = v._values
            off_name = ragged_offsets_map.get(k)
            if (
                off_name is not None
                and off_name not in bound
                and off_name not in unwrapped
            ):
                unwrapped[off_name] = v.offsets
        elif (
            hasattr(v, "numpy")
            and callable(v.numpy)
            and not isinstance(v, np.ndarray)
        ):
            arr = v.numpy()
            unwrapped[k] = arr
            contract_supplied[k] = arr
        else:
            unwrapped[k] = v
            contract_supplied[k] = v

    for pname, off_name in ragged_offsets_map.items():
        if pname not in bound:
            continue
        typ = term_params.get(pname)
        if typ is not None and any(getattr(typ, "ragged", ())):
            if off_name not in unwrapped and off_name not in bound:
                raise TypeError(
                    f"{kernel.name}(): ragged argument {pname!r} expects Rows or "
                    f"ragged Arr, got {type(bound[pname]).__name__}"
                )
    return contract_supplied, unwrapped


def _build_term_contract(
    schedule: Any,
    *,
    static_inputs: Any,
    checking_once: Any,
    auto_check_once: bool,
    reject_ragged_exc: type[Exception] | None = None,
) -> tuple[Any, frozenset[str], frozenset[str]]:
    """Build ``(CallContract, static_set, written)`` for a Schedule (zero ``loopy``)."""
    term = getattr(schedule, "_term", None) or getattr(schedule, "term", None)
    if term is None:
        return None, frozenset(), frozenset()

    written = frozenset(stmt.assignee.array for stmt in term.stmts)
    param_names = set(term.param_names)

    def _parse_names(val: Any, label: str) -> set[str]:
        if not val:
            return set()
        if val is True or val == "auto":
            return {n for n in param_names if n not in written}
        names = [val] if isinstance(val, str) else list(val)
        for nm in names:
            if nm not in param_names:
                raise ValueError(
                    f"{label}: {nm!r} is not a parameter of {term.name!r}; "
                    f"available: {sorted(param_names)}"
                )
        return set(names)

    s_names = _parse_names(static_inputs, "static_inputs")
    c_names = _parse_names(checking_once, "checking_once")
    static_set = set(s_names)
    once_names = set(s_names | c_names)
    if auto_check_once:
        ro = {n for n in param_names if n not in written}
        static_set |= ro
        once_names |= ro

    from loopty.backends.device_contract import CallContract

    params_map = dict(term.params)
    if reject_ragged_exc is not None:
        from loopty.ir.term import ArrType

        for typ in params_map.values():
            if isinstance(typ, ArrType) and any(typ.ragged):
                raise reject_ragged_exc(
                    "Ragged Arr parameters require LoopyBackend/Rows runtime"
                )

    contract = CallContract(params_map, queue=None, once=once_names)
    return contract, frozenset(static_set), written


class _CachedCKernelMixin:
    """Shared host C kernel interface for LIR and Loopy cached C kernels."""

    name: str
    cache_hit: bool
    cache_tier: str
    load_time_ms: float
    call_count: int
    _call_plan: CallPlan
    _call_gate: Any
    _entry_check_artifact: Any
    _static_inputs: frozenset[str]
    _contract: Any
    _user_param_names: tuple[str, ...]
    _allowed_kw_names: frozenset[str]
    _fast_try_call: Any
    _contract_sink: Any
    _single_written: tuple[str, int] | None
    _written_user_positions: tuple[tuple[str, int], ...]

    @property
    def call_plan(self) -> Any:
        """Shared :class:`~loopty.backends.call_plan.CallPlan` for this kernel."""
        return self._call_plan

    @property
    def call_gate(self) -> Any:
        """Shared :class:`~loopty.backends._checked_call_gate.CheckedCallGate`."""
        return self._call_gate

    @property
    def written_names(self) -> frozenset[str]:
        """Names of output/mutated parameters written by this kernel."""
        return frozenset(getattr(self, "_written_names", ()))

    @property
    def param_names(self) -> tuple[str, ...]:
        """Ordered public parameter names accepted by this compiled kernel."""
        return tuple(self._user_param_names)

    @property
    def entry_check_c_source(self) -> str:
        """Generated companion C99 entry-check source, or empty string."""
        if self._entry_check_artifact is None:
            return ""
        return str(self._entry_check_artifact.c_source)

    def check_report(self) -> dict[str, Any]:
        """Structured report of classified checks and layout-table statistics."""
        return self._call_plan.report()

    @property
    def static_inputs(self) -> frozenset[str]:
        """Parameter names validated once per live buffer via ``checking_once``."""
        return self._static_inputs

    @property
    def contract(self) -> Any:
        return self._contract

    def _bind_args(
        self, args: tuple[Any, ...], kwargs: Mapping[str, Any]
    ) -> dict[str, Any]:
        if "queue" in kwargs and "queue" not in self._allowed_kw_names:
            raise TypeError(
                f"{self.name} is a host C kernel and does not accept queue="
            )
        n_max = len(self._user_param_names)
        if len(args) > n_max:
            raise TypeError(
                f"{self.name}() takes at most {n_max} positional arguments "
                f"({len(args)} given)"
            )
        bound: dict[str, Any] = {}
        for pname, val in zip(self._user_param_names, args, strict=False):
            bound[pname] = val
        for k, v in kwargs.items():
            if k not in self._allowed_kw_names:
                raise TypeError(
                    f"{self.name}() got an unexpected keyword argument {k!r}; "
                    f"expected parameters: {', '.join(self._user_param_names)}"
                )
            if k in bound:
                raise TypeError(f"{self.name}() got multiple values for argument {k!r}")
            bound[k] = v
        return bound

    def bind(self, *args: Any, **kwargs: Any) -> BoundCallPlan:
        """Bind fixed host arrays once and return a zero-overhead callable.

        Supports zero-copy same-layout buffer swaps via ``bound(rhs=new_rhs)``
        and ``bound.replace(rhs=new_rhs)``, re-running address overlap and
        value checks cleanly without copying.
        """
        return bind_lir_kernel(self, args, kwargs)

    def __call__(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        rec = getattr(self, "_record_telemetry", None)
        t0 = time.perf_counter() if rec is not None else 0.0
        fast = self._fast_try_call
        fast_rc: int | None = None
        if fast is not None and self._contract_sink.get() is None:
            fast_rc = fast(*args, **kwargs) if kwargs else fast(*args)
            if fast_rc >= 0:
                plan = self._call_plan
                plan.layout_table.hits += 1
                if plan._has_active_value_checks:
                    plan._record_value_check_runs()
                self.call_count += 1
                if rec is not None:
                    rec.record((time.perf_counter() - t0) * 1000.0)
                sw = self._single_written
                if sw is not None:
                    nm, pos = sw
                    return {nm: args[pos] if pos < len(args) else kwargs[nm]}
                n_pos = len(args)
                return {
                    nm: args[pos] if pos < n_pos else kwargs[nm]
                    for nm, pos in self._written_user_positions
                }
        result = execute_lir_kernel(self, args, kwargs, fast_rc=fast_rc)
        self.call_count += 1
        if rec is not None:
            rec.record((time.perf_counter() - t0) * 1000.0)
        return result

    def launch(
        self,
        queue: Any,
        *args: Any,
        wait_for: Any = None,
        auto_events: bool = True,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Host launch API matching :class:`~loopty.backends.compiled.Compiled`."""
        del wait_for, auto_events
        if queue is not None:
            raise TypeError(
                f"{self.name} is a host C kernel; pass queue=None to launch()"
            )
        return self(*args, **kwargs)

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(name={self.name!r}, cache_hit={self.cache_hit}, "
            f"tier={self.cache_tier!r}, load_ms={self.load_time_ms:.2f})"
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
    contract_supplied: Mapping[str, Any] | None = None,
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
    from loopty.ir._lir_shapes import _is_ragged_value, _solve_linear_axes_fixpoint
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

    supplied_src = contract_supplied if contract_supplied is not None else unwrapped
    ragged_offsets_map: Mapping[str, str] = (
        getattr(kernel, "_ragged_offsets_map", None) or {}
    )
    size_hints: Mapping[str, int] = getattr(kernel, "_size_hints", None) or {}

    no_tables(supplied_src)
    for cname, cval in kernel._const_values.items():
        if cname in unwrapped:
            passed_cval = unwrapped[cname]
            if cval is None:
                if passed_cval is not None:
                    raise TypeError(
                        f"{kernel.name} was compiled with {cname}=None, "
                        f"got {type(passed_cval).__name__}"
                    )
            elif passed_cval != cval:
                raise TypeError(
                    f"{kernel.name} was compiled with {cname}={cval!r}, "
                    f"got {passed_cval!r}"
                )

    # 1. Full CallContract check (disjointness, shapes, Fin/Nat/Int/Bool/Distinct,
    #    ragged offsets/monotonicity/sibling-agreement, scalar sorts, writeable outputs)
    #    whenever term_params exist.
    supplied: dict[str, Any] = {}
    if kernel._term_params:
        supplied = {
            pname: supplied_src[pname]
            for pname in kernel._term_params
            if pname in supplied_src
        }
        if kernel._contract is not None:
            kernel._contract.check(
                kernel._term_params,
                supplied,
                ragged_offsets_map,
                kernel._written_names,
            )
        else:
            disjoint_arguments(supplied, kernel._written_names)
            writeable_outputs(kernel._term_params, supplied, kernel._written_names)

    # 2. Solve symbolic sizes (arrays first, then Schedule size hints) and
    #    validate LIR + Term shapes strictly.
    sizes = _solve_symbolic_sizes_from_shapes(kernel.lir_kernel.params, unwrapped)
    if kernel._term_params:
        t_sizes = resolve_sizes(kernel._term_params, supplied)
        for k, v in t_sizes.items():
            sizes.setdefault(k, v)
    _solve_linear_axes_fixpoint(kernel.lir_kernel.params, unwrapped, sizes)
    if size_hints:
        added_hint = False
        for hk, hv in size_hints.items():
            if hk not in sizes and not isinstance(hv, bool):
                sizes[hk] = int(hv)
                added_hint = True
        if added_hint:
            _solve_linear_axes_fixpoint(kernel.lir_kernel.params, unwrapped, sizes)
    ragged_bufs = frozenset(ragged_offsets_map) | frozenset(
        pname
        for pname, ptyp in kernel._term_params.items()
        if any(getattr(ptyp, "ragged", ()))
    )
    validate_lir_buffer_shapes_fallback(
        kernel.name,
        kernel.lir_kernel.params,
        unwrapped,
        sizes,
        ragged_buffers=ragged_bufs,
    )
    if kernel._term_params:
        if kernel._const_values:
            stated_shapes(kernel._term_params, supplied, kernel._const_values)
        shape_checks(kernel._term_params, supplied, sizes)
    kernel._call_gate.check_size_conditions(sizes)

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
                orig_val = supplied_src.get(pname)
                outputs[pname] = orig_val if _is_ragged_value(orig_val) else arr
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
        const_parts: list[tuple[str, Any]] = []
        for k in sorted(kernel._const_values):
            v = unwrapped.get(k)
            expected = kernel._const_values[k]
            if expected is None:
                if v is not None:
                    return None
                const_parts.append((k, None))
            else:
                if isinstance(v, np.ndarray):
                    return None
                const_parts.append((k, v))
        parts.append(tuple(const_parts))
    return tuple(parts)


def _run_slow_for_kernel(
    kernel: Any,
    bound: Mapping[str, Any],
    unwrapped: Mapping[str, Any],
    *,
    for_bind: bool,
    contract_supplied: Mapping[str, Any] | None = None,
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
    validator = getattr(kernel, "_run_slow_validation", None)
    if callable(validator):
        return validator(bound, unwrapped, for_bind=for_bind)
    return _run_slow_lir_validation(
        kernel, unwrapped, for_bind=for_bind, contract_supplied=contract_supplied
    )


def execute_lir_kernel(
    kernel: Any,
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
    *,
    fast_rc: int | None = None,
) -> dict[str, Any]:
    """Execute a cached C kernel (LIR or Loopy) through its shared :class:`CallPlan`."""
    plan: CallPlan = kernel._call_plan
    call_gate = kernel._call_gate

    # 1. C Py_buffer fast path (known layout, ~3-4 us for 10 arrays!)
    if fast_rc is None and call_gate.fast_dispatch_allowed:
        fast_rc = plan.try_fast_call(args, kwargs)
    if fast_rc is not None and fast_rc >= 0:
        return _extract_outputs_from_args(kernel, args, kwargs)

    bound = kernel._bind_args(args, kwargs)
    contract_supplied, unwrapped = _prepare_lir_call_args(kernel, bound)
    ragged_offsets_map: Mapping[str, str] = (
        getattr(kernel, "_ragged_offsets_map", None) or {}
    )

    # Handle compiled entry-check failure from fast path (fail-closed!)
    if fast_rc is not None and fast_rc <= FAST_DISPATCH_EC_BASE:
        ec_code = -(fast_rc - FAST_DISPATCH_EC_BASE)
        buf_list = [unwrapped.get(nm) for nm in plan.buffer_names]
        handle_entry_check_failure(
            kernel.name,
            ec_code,
            slow_check=lambda: _run_slow_for_kernel(
                kernel,
                bound,
                unwrapped,
                for_bind=False,
                contract_supplied=contract_supplied,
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
        src_map = (
            bound
            if getattr(kernel, "_contract_uses_bound", False)
            else contract_supplied
        )
        supplied = {
            pname: src_map[pname]
            for pname in kernel._term_params
            if pname in src_map
        }
        once_ok = _all_once_buffers_proven(
            kernel._contract, kernel._term_params, supplied, entry.sizes
        )
        art_hit = plan.entry_check_artifact
        can_use_c_ec_hit = (
            plan._ec_ctypes_fn is not None
            and not ragged_offsets_map
            and art_hit is not None
            and len(entry.extents_flat) == sum(art_hit.buffer_ranks)
        )
        if not once_ok and kernel._contract is not None:
            # Unproven static_inputs buffer -> run slow check to validate & remember!
            kernel._contract.check(
                kernel._term_params,
                supplied,
                ragged_offsets_map,
                kernel._written_names,
            )
        elif plan._has_active_value_checks:
            if can_use_c_ec_hit:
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
                        slow_check=lambda: _run_slow_for_kernel(
                            kernel,
                            bound,
                            unwrapped,
                            for_bind=False,
                            contract_supplied=contract_supplied,
                        ),
                        buf_names=plan.buffer_names,
                        arrays=buf_arrays,
                        written_indices=plan.written_indices,
                    )
                else:
                    plan._record_value_check_runs()
            elif kernel._contract is not None:
                kernel._contract.check(
                    kernel._term_params,
                    supplied,
                    ragged_offsets_map,
                    kernel._written_names,
                )
                plan._record_value_check_runs()

        if call_gate.has_runtime_bounds_check:
            call_gate.check_runtime_bounds(supplied, entry.sizes)

        # Assemble C args from cached scalars + fresh buffer pointers
        from loopty.backends.c_cache import _dummy_ptr
        from loopty.ir._lir_shapes import _is_ragged_value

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
                    orig_val = contract_supplied.get(pname)
                    outputs[pname] = orig_val if _is_ragged_value(orig_val) else arr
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
    ) = _run_slow_for_kernel(
        kernel,
        bound,
        unwrapped,
        for_bind=False,
        contract_supplied=contract_supplied,
    )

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

    if call_gate.has_runtime_bounds_check:
        src_map = (
            bound
            if getattr(kernel, "_contract_uses_bound", False)
            else contract_supplied
        )
        supplied_miss = {
            pname: src_map[pname]
            for pname in kernel._term_params
            if pname in src_map
        }
        call_gate.check_runtime_bounds(supplied_miss, sizes)

    kernel._c_fn(*c_args)
    return outputs


def bind_lir_kernel(
    kernel: Any,
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
) -> BoundCallPlan:
    """Bind fixed host arrays to a cached C kernel (zero-copy)."""
    bound = kernel._bind_args(args, kwargs)
    contract_supplied, unwrapped = _prepare_lir_call_args(kernel, bound)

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
    ) = _run_slow_for_kernel(
        kernel,
        bound,
        unwrapped,
        for_bind=True,
        contract_supplied=contract_supplied,
    )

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

    ragged_offsets_map: Mapping[str, str] = (
        getattr(kernel, "_ragged_offsets_map", None) or {}
    )
    bound_ragged = {k: bound[k] for k in ragged_offsets_map if k in bound}

    def _slow_validator(buf_map: Mapping[str, Any]) -> None:
        merged_bound = {**scalar_snapshot, **buf_map, **bound_ragged}
        c_sup, unwr = _prepare_lir_call_args(kernel, merged_bound)
        _run_slow_for_kernel(
            kernel, merged_bound, unwr, for_bind=True, contract_supplied=c_sup
        )

    once_tokens = _once_tokens_for(kernel._contract, unwrapped)

    bound_plan = BoundCallPlan(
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
    call_gate = kernel._call_gate
    if call_gate.has_runtime_bounds_check:
        src_map = (
            bound
            if getattr(kernel, "_contract_uses_bound", False)
            else contract_supplied
        )
        return call_gate.wrap_bound_plan(
            bound_plan,
            term_params=kernel._term_params,
            bound_supplied={
                pname: src_map[pname]
                for pname in kernel._term_params
                if pname in src_map
            },
            sizes=dict(sizes),
        )
    return bound_plan
