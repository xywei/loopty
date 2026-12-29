# SPDX-License-Identifier: MIT
"""Persistent disk-cached ``loopy`` C99 compilation for affine ``Schedule``s.

Enforces Loopty's core architectural split:

- **``loopy``** is a hard dependency and lowers **all** affine
  :class:`~loopty.Schedule` computations (including ``substitute``,
  ``fuse(..., shift=...)``, ``tile``, ``split``, ``skew``, ``window``,
  ``expand_reduction``, and checked CPU presets) via ``isl.AstBuild``.
- **``LIR``** is strictly the non-polyhedral glue layer above ``loopy`` and
  below ``TermIR`` (``LIRWhile``, ``LIRKernelCall``, ragged/CSR control flow,
  explicit ``LIRKernel`` / ``LIRSchedule``, and AOT glue).

Compiled C99 shared libraries emitted by ``loopy`` are cached on disk via
:func:`loopty.backends.c_cache.compile_c_source_cached` for ``< 2 ms`` warm
reloads, guarded by full runtime contract & shape validation on every call
before touching C memory.
"""

from __future__ import annotations

import contextlib
import ctypes
import inspect
from collections.abc import Mapping, Sequence
from typing import Any, Literal

__all__ = [
    "CachedLoopyCKernel",
    "LoopyCCacheFallbackNeeded",
    "compile_loopy_c_cached",
]


class LoopyCCacheFallbackNeeded(RuntimeError):
    """Raised internally when a schedule should delegate to ``Schedule.compiled()``."""


def _dummy_ptr(np_dtype: Any) -> int:
    from loopty.backends.c_cache import _dummy_ptr as _c_dummy_ptr

    return _c_dummy_ptr(str(np_dtype))


def _untagged_plain_schedule(schedule: Any) -> Any | None:
    """Return a copy of ``schedule`` without parallel/SIMD/unroll tags, if any."""
    tags = getattr(schedule, "_tags", None)
    if not tags:
        return None
    # Replay the schedule dropping purely backend execution tags (parallel/simd/unroll)
    # so plain C99 readback can verify the exact loop nest & arithmetic semantics.
    steps = getattr(schedule, "_steps", ())
    tag_ops = frozenset(
        {"parallel", "simd", "vectorize", "unroll", "on_groups", "on_items"}
    )
    kept_steps = [st for st in steps if st and st[0] not in tag_ops]
    if len(kept_steps) == len(steps):
        return None
    try:
        from loopty.schedule.helpers import _replaying

        base = type(schedule)(
            schedule._first_source,
            target=schedule._target,
            sizes=dict(getattr(schedule, "_sizes", {})),
            strict_soundness=getattr(schedule, "_strict_soundness", None),
            _layouts=(
                dict(schedule._layouts)
                if getattr(schedule, "_layouts", None)
                else None
            ),
        )
        return _replaying(
            base,
            tuple(kept_steps),
            tuple("" for _ in kept_steps),
        )
    except Exception:
        return None


def _run_loopy_readback(
    schedule: Any,
    c_source: str,
    *,
    verify_readback: bool | Literal["strict"],
) -> tuple[Any, Any, list[str]]:
    """Verify ``loopy``-emitted C99 against the original ``Schedule`` / ``Term``."""
    from loopty.verify.c_readback import report_from_legacy_read_back
    from loopty.verify.read_back import read_back

    evidence: list[str] = []
    rb = read_back(schedule, code=c_source)
    report = report_from_legacy_read_back(rb)
    plain_report: Any = None

    if report.verdict == "accepted":
        evidence.append("readback-checked")
        plain_report = report
    elif report.verdict == "refused":
        raise ValueError(
            f"L3 C99 readback REFUSED emitted code for {schedule._term.name!r}: "
            f"{report.reason}"
        )
    else:
        if verify_readback == "strict":
            raise ValueError(
                f"L3 C99 readback strict mode refused verdict={report.verdict!r} for "
                f"{schedule._term.name!r}: {report.reason}"
            )
        plain_sched = _untagged_plain_schedule(schedule)
        if plain_sched is not None:
            from loopty.backends.executor import emit_code

            plain_c = emit_code(plain_sched)
            plain_rb = read_back(plain_sched, code=plain_c)
            plain_report = report_from_legacy_read_back(plain_rb)
            if plain_report.verdict == "refused":
                raise ValueError(
                    f"L3 plain-C99 readback REFUSED kernel {schedule._term.name!r}: "
                    f"{plain_report.reason}"
                )
    return report, plain_report, evidence


class CachedLoopyCKernel:
    """Disk-cached ``ctypes`` callable for a ``loopy``-lowered affine ``Schedule``.

    Enforces full runtime :func:`~loopty.ir.contract.check_arguments` (exact
    ``ndim``, symbolic & concrete axis shapes, dtypes, aliasing, contiguity,
    and refined ``Fin``/``Nat`` bounds) on every call before invoking C.
    """

    backend: str = "loopy"

    def __init__(
        self,
        *,
        name: str,
        c_source: str,
        shared: Any,
        c_params: tuple[Any, ...],
        argtypes: list[Any],
        user_param_names: tuple[str, ...],
        term_params: Mapping[str, Any],
        written_names: frozenset[str],
        deferred_counts: tuple[str, ...] = (),
        contract: Any = None,
        static_inputs: frozenset[str] = frozenset(),
        size_conditions: tuple[Any, ...] = (),
        const_values: Mapping[str, Any] | None = None,
        entry_check_artifact: Any = None,
        max_layout_entries: int = 64,
        basis: Any = None,
        evidence: tuple[str, ...] = (),
        readback_report: Any = None,
        plain_readback_report: Any = None,
        preset: Any = None,
    ) -> None:
        self.name = name
        self.c_source = c_source
        self._shared = shared
        self.so_path = shared.so_path
        self.cache_key = shared.cache_key
        self.cache_hit = shared.cache_hit
        self.cache_tier = shared.cache_tier
        self.load_time_ms = shared.load_time_ms
        self.compile_flags = shared.compile_flags
        self.compiler_id = shared.compiler_id
        self.isa_tag = shared.isa_tag
        self.basis = basis
        self.evidence = tuple(evidence)
        self.readback_report = readback_report
        self.plain_readback_report = plain_readback_report
        self.preset = preset
        self._c_params = tuple(c_params)
        self._argtypes = list(argtypes)
        self._user_param_names = tuple(user_param_names)
        self._term_params = dict(term_params)
        self._written_names = frozenset(written_names)
        self._deferred_counts = tuple(deferred_counts)
        self._contract = contract
        self._static_inputs = frozenset(static_inputs)
        self._size_conditions = tuple(size_conditions)
        self._const_values = dict(const_values or {})
        self._entry_check_artifact = entry_check_artifact
        self._max_layout_entries = int(max_layout_entries)
        self.call_count: int = 0
        self._c_param_names = frozenset(p.name for p in self._c_params)
        self._allowed_kw_names = (
            frozenset(self._user_param_names)
            | self._c_param_names
            | frozenset(self._const_values)
        )

        fn = shared.fn
        fn.restype = None
        fn.argtypes = self._argtypes
        self._c_fn = fn

        buf_names: list[str] = []
        buf_dtypes: list[str] = []
        buf_c_positions: list[int] = []
        size_scalar_user_params: list[str] = []
        c_pos = 0
        for cp in self._c_params:
            dt_name = str(cp.dtype.name)
            if cp.is_pointer:
                buf_names.append(cp.name)
                buf_dtypes.append(dt_name)
                buf_c_positions.append(c_pos)
                c_pos += 1
            elif dt_name in ("complex64", "complex128"):
                c_pos += 2
            else:
                if dt_name.startswith(("int", "uint")):
                    size_scalar_user_params.append(cp.name)
                c_pos += 1
        self._buf_dtypes = tuple(buf_dtypes)
        self._written_user_positions = tuple(
            (pname, idx)
            for idx, pname in enumerate(self._user_param_names)
            if pname in self._written_names
        )
        self._single_written = (
            self._written_user_positions[0]
            if len(self._written_user_positions) == 1
            else None
        )

        from loopty.backends.call_plan import CallPlan
        from loopty.backends.hooks import CONTRACT_SINK

        self._contract_sink = CONTRACT_SINK
        self._call_plan = CallPlan(
            name=name,
            user_param_names=self._user_param_names,
            buffer_names=tuple(buf_names),
            term_params=self._term_params,
            written_names=self._written_names,
            contract=self._contract,
            check_contract=True,
            size_conditions=self._size_conditions,
            const_values=self._const_values,
            static_inputs=self._static_inputs,
            lib=shared.lib,
            entry_check_artifact=entry_check_artifact,
            size_scalar_user_params=tuple(size_scalar_user_params),
            buf_c_arg_positions=tuple(buf_c_positions),
            max_layout_entries=self._max_layout_entries,
        )
        self._fast_try_call = (
            self._call_plan._fast_plan.try_call
            if (
                self._call_plan._fast_plan is not None
                and not self._call_plan._has_once_value_checks
            )
            else None
        )

        self.__signature__ = inspect.Signature(
            [
                inspect.Parameter(pname, inspect.Parameter.POSITIONAL_OR_KEYWORD)
                for pname in self._user_param_names
            ]
        )

    @property
    def call_plan(self) -> Any:
        """Shared :class:`~loopty.backends.call_plan.CallPlan` for this kernel."""
        return self._call_plan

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
        return self._static_inputs

    @property
    def contract(self) -> Any:
        return self._contract

    def checking_once(self, *names: str) -> CachedLoopyCKernel:
        """Return a view checking ``names`` once per live buffer."""
        from loopty.backends.device_contract import CallContract

        target_names = tuple(names) if names else tuple(self._term_params.keys())
        if self._contract is None:
            new_contract = CallContract(
                self._term_params, queue=None, once=set(target_names)
            )
        else:
            new_contract = self._contract.checking_once(target_names)
        return CachedLoopyCKernel(
            name=self.name,
            c_source=self.c_source,
            shared=self._shared,
            c_params=self._c_params,
            argtypes=self._argtypes,
            user_param_names=self._user_param_names,
            term_params=self._term_params,
            written_names=self._written_names,
            deferred_counts=self._deferred_counts,
            contract=new_contract,
            static_inputs=self._static_inputs | frozenset(target_names),
            size_conditions=self._size_conditions,
            const_values=self._const_values,
            entry_check_artifact=self._entry_check_artifact,
            max_layout_entries=self._max_layout_entries,
            basis=self.basis,
            evidence=self.evidence,
            readback_report=self.readback_report,
            plain_readback_report=self.plain_readback_report,
            preset=self.preset,
        )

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

    def _build_layout_key(self, unwrapped: Mapping[str, Any]) -> tuple[Any, ...] | None:
        import numpy as np

        from loopty.backends.call_plan import array_layout_key

        parts: list[Any] = []
        for cp in self._c_params:
            pname = cp.name
            if cp.is_pointer:
                val = unwrapped.get(pname)
                if val is None:
                    return None
                lk = array_layout_key(val)
                if lk is None:
                    return None
                parts.append(lk)
            else:
                if pname in unwrapped:
                    val = unwrapped[pname]
                    dt_name = str(cp.dtype.name)
                    if dt_name in ("float32", "float64") and type(val) in (float, int):
                        parts.append(("f", type(val)))
                    elif dt_name in ("complex64", "complex128") and type(val) in (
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
        if self._const_values:
            parts.append(
                tuple((k, unwrapped.get(k)) for k in sorted(self._const_values))
            )
        return tuple(parts)

    def _run_slow_validation(
        self,
        bound: Mapping[str, Any],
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
        import numpy as np

        from loopty.backends.call_plan import compute_byte_span_rel
        from loopty.backends.native_c import _DTYPE_NAME_TO_CTYPES
        from loopty.ir.contract import (
            argument_array,
            check_arguments,
            resolve_sizes,
            stated_shapes,
            stored_number,
        )
        from loopty.ir.term import ArrType

        for pname in self._user_param_names:
            if pname not in bound:
                raise TypeError(
                    f"{self.name}() missing required argument {pname!r}"
                )
        for cname, cval in self._const_values.items():
            if cname in bound and bound[cname] != cval:
                raise TypeError(
                    f"{self.name} was compiled with {cname}={cval!r}, "
                    f"got {bound[cname]!r}"
                )

        supplied = {
            pname: bound[pname]
            for pname in self._term_params
            if pname in bound
        }
        check_arguments(
            self._term_params,
            supplied,
            {},
            written=self._written_names,
            deferred_counts=self._deferred_counts,
            checks=self._contract,
        )
        if self._const_values:
            stated_shapes(self._term_params, supplied, self._const_values)

        sizes = resolve_sizes(self._term_params, supplied)
        # Validate any explicitly passed C size scalar against inferred array sizes!
        for cp in self._c_params:
            if (
                not cp.is_pointer
                and cp.name not in self._term_params
                and cp.name in unwrapped
            ):
                raw_sz = unwrapped[cp.name]
                if isinstance(raw_sz, bool) or not isinstance(
                    raw_sz, (int, np.integer)
                ):
                    raise ValueError(
                        f"{self.name}(): size parameter {cp.name!r} must be "
                        f"an integer, got {raw_sz!r}"
                    )
                given_sz = int(raw_sz)
                if given_sz < 0:
                    raise ValueError(
                        f"{self.name}(): size parameter {cp.name!r} must be "
                        f"non-negative, got {given_sz}"
                    )
                if cp.name in sizes and sizes[cp.name] != given_sz:
                    raise ValueError(
                        f"shape mismatch in {self.name}(): explicit "
                        f"{cp.name}={given_sz} disagrees with array shapes "
                        f"({cp.name}={sizes[cp.name]})"
                    )
                sizes[cp.name] = given_sz
        if self._size_conditions:
            from loopty.ir.size_conditions import check_size_conditions

            check_size_conditions(self.name, self._size_conditions, sizes)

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

        for cp in self._c_params:
            pname = cp.name
            want_dt = np.dtype(cp.dtype)
            if cp.is_pointer:
                if pname not in unwrapped:
                    raise TypeError(
                        f"{self.name}() missing required buffer argument {pname!r}"
                    )
                raw_arr = unwrapped[pname]
                written = (not cp.is_const) or (pname in self._written_names)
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
                        self.name,
                        pname,
                        raw_arr,
                        want_dt,
                        written=written,
                        held=for_bind,
                    )
                    keepalive.append(arr)
                dptr = _dummy_ptr(want_dt.name)
                dummy_ptrs.append(dptr)
                span = compute_byte_span_rel(arr.shape, arr.strides, arr.itemsize)
                ptr = dptr if span[0] == 0 else int(arr.ctypes.data)
                c_args.append(ctypes.c_void_p(ptr))
                buf_arrays.append(arr)
                buf_spans.append(span)
                buf_ptrs.append(ptr)
                if pname in self._written_names:
                    outputs[pname] = arr
            else:
                if pname in unwrapped:
                    val = unwrapped[pname]
                elif pname in sizes:
                    val = sizes[pname]
                else:
                    raise TypeError(
                        f"{self.name}() missing required scalar argument {pname!r}"
                    )
                dt_name = want_dt.name
                if dt_name in ("complex64", "complex128"):
                    comp = ctypes.c_float if dt_name == "complex64" else ctypes.c_double
                    cval = complex(val)
                    c_args.extend((comp(cval.real), comp(cval.imag)))
                    f64_vals.extend((float(cval.real), float(cval.imag)))
                elif dt_name == "bool":
                    bval = bool(val)
                    c_args.append(ctypes.c_bool(bval))
                    i64_vals.append(1 if bval else 0)
                elif dt_name == "float16":
                    direct_ok = False
                    bits = int(np.float16(val).view(np.uint16))
                    c_args.append(ctypes.c_uint16(bits))
                elif want_dt.kind in ("i", "u"):
                    ctype = _DTYPE_NAME_TO_CTYPES[dt_name]
                    whole = int(stored_number(pname, val, want_dt))
                    c_args.append(ctype(whole))
                    i64_vals.append(whole)
                else:
                    ctype = _DTYPE_NAME_TO_CTYPES[dt_name]
                    fval = float(val)
                    c_args.append(ctype(fval))
                    f64_vals.append(fval)

        for wname in self._written_names:
            if wname not in outputs and wname in unwrapped:
                wval = unwrapped[wname]
                if isinstance(self._term_params.get(wname), ArrType):
                    outputs[wname] = wval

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

    def bind(self, *args: Any, **kwargs: Any) -> Any:
        """Bind fixed host arrays once and return a zero-overhead callable.

        Supports zero-copy same-layout buffer swaps via ``bound(rhs=new_rhs)``
        and ``bound.replace(rhs=new_rhs)``.
        """
        import numpy as np

        from loopty.backends._lir_call_plan import _once_tokens_for
        from loopty.backends.call_plan import (
            BoundCallPlan,
            handle_entry_check_failure,
            run_compiled_entry_check_py,
        )

        bound = self._bind_args(args, kwargs)
        unwrapped: dict[str, Any] = {}
        for k, v in bound.items():
            if (
                hasattr(v, "numpy")
                and callable(v.numpy)
                and not isinstance(v, np.ndarray)
            ):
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
        ) = self._run_slow_validation(bound, unwrapped, for_bind=True)

        plan = self._call_plan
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
                    self.name,
                    rc,
                    slow_check=lambda: None,
                    buf_names=plan.buffer_names,
                    arrays=buf_arrays,
                    written_indices=plan.written_indices,
                )

        scalar_snapshot = {
            k: v for k, v in unwrapped.items() if k not in set(plan.buffer_names)
        }

        def _slow_val(buf_map: Mapping[str, Any]) -> None:
            merged = {**scalar_snapshot, **buf_map}
            self._run_slow_validation(merged, merged, for_bind=True)

        return BoundCallPlan(
            kernel=self,
            call_plan=plan,
            lib=self._shared.lib,
            c_fn=self._c_fn,
            buf_names=plan.buffer_names,
            bound_arrays=tuple(buf_arrays),
            written_names=self._written_names,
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
            slow_validator=_slow_val,
            once_tokens=_once_tokens_for(self._contract, unwrapped),
        )

    def __call__(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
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
                sw = self._single_written
                if sw is not None:
                    nm, pos = sw
                    return {nm: args[pos] if pos < len(args) else kwargs[nm]}
                n_pos = len(args)
                return {
                    nm: args[pos] if pos < n_pos else kwargs[nm]
                    for nm, pos in self._written_user_positions
                }

        import numpy as np

        from loopty.backends._fast_dispatch import (
            FAST_DISPATCH_EC_BASE,
            FAST_DISPATCH_POSSIBLE_OVERLAP,
        )
        from loopty.backends._lir_call_plan import _all_once_buffers_proven
        from loopty.backends.call_plan import (
            LayoutEntry,
            check_address_overlap,
            handle_entry_check_failure,
            run_compiled_entry_check_py,
        )
        from loopty.backends.native_c import _DTYPE_NAME_TO_CTYPES

        plan = self._call_plan
        bound = self._bind_args(args, kwargs)
        unwrapped: dict[str, Any] = {}
        for k, v in bound.items():
            if (
                hasattr(v, "numpy")
                and callable(v.numpy)
                and not isinstance(v, np.ndarray)
            ):
                unwrapped[k] = v.numpy()
            else:
                unwrapped[k] = v

        if fast_rc is not None and fast_rc <= FAST_DISPATCH_EC_BASE:
            ec_code = -(fast_rc - FAST_DISPATCH_EC_BASE)
            buf_list = [unwrapped.get(nm) for nm in plan.buffer_names]
            handle_entry_check_failure(
                self.name,
                ec_code,
                slow_check=lambda: self._run_slow_validation(
                    bound, unwrapped, for_bind=False
                ),
                buf_names=plan.buffer_names,
                arrays=buf_list,
                written_indices=plan.written_indices,
            )

        # Layout lookup BEFORE layout checks!
        layout_key = (
            None
            if fast_rc == FAST_DISPATCH_POSSIBLE_OVERLAP
            else self._build_layout_key(unwrapped)
        )
        entry = (
            plan.layout_table.lookup(layout_key)
            if layout_key is not None
            else None
        )

        if entry is not None and entry.direct_buffers_ok:
            buf_arrays = [unwrapped[nm] for nm in plan.buffer_names]
            check_address_overlap(
                plan.buffer_names,
                buf_arrays,
                entry.buf_spans,
                plan.written_indices,
            )
            supplied = {
                pname: bound[pname]
                for pname in self._term_params
                if pname in bound
            }
            once_ok = _all_once_buffers_proven(
                self._contract, self._term_params, supplied, entry.sizes
            )
            if not once_ok and self._contract is not None:
                self._contract.check(
                    self._term_params, supplied, {}, self._written_names
                )
            elif plan._has_active_value_checks:
                if plan._ec_ctypes_fn is not None:
                    ptrs = [
                        _dummy_ptr(dt) if sp[0] == 0 else int(arr.ctypes.data)
                        for arr, sp, dt in zip(
                            buf_arrays, entry.buf_spans, self._buf_dtypes, strict=True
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
                            self.name,
                            rc,
                            slow_check=lambda: self._run_slow_validation(
                                bound, unwrapped, for_bind=False
                            ),
                            buf_names=plan.buffer_names,
                            arrays=buf_arrays,
                            written_indices=plan.written_indices,
                        )
                    else:
                        plan._record_value_check_runs()
                elif self._contract is not None:
                    self._contract.check(
                        self._term_params, supplied, {}, self._written_names
                    )

            c_args: list[Any] = []
            outputs: dict[str, Any] = {}
            b_idx = 0
            for cp in self._c_params:
                pname = cp.name
                dt_name = str(cp.dtype.name)
                if cp.is_pointer:
                    arr = buf_arrays[b_idx]
                    ptr = (
                        _dummy_ptr(dt_name)
                        if entry.buf_spans[b_idx][0] == 0
                        else int(arr.ctypes.data)
                    )
                    c_args.append(ctypes.c_void_p(ptr))
                    if pname in self._written_names:
                        outputs[pname] = arr
                    b_idx += 1
                elif pname in unwrapped:
                    val = unwrapped[pname]
                    if dt_name in ("complex64", "complex128"):
                        comp = (
                            ctypes.c_float
                            if dt_name == "complex64"
                            else ctypes.c_double
                        )
                        cval = complex(val)
                        c_args.extend((comp(cval.real), comp(cval.imag)))
                    elif dt_name == "bool":
                        c_args.append(ctypes.c_bool(bool(val)))
                    elif cp.dtype.kind in ("i", "u"):
                        c_args.append(_DTYPE_NAME_TO_CTYPES[dt_name](int(val)))
                    else:
                        c_args.append(_DTYPE_NAME_TO_CTYPES[dt_name](float(val)))
                else:
                    c_args.append(entry.cached_scalars[pname])
            self._c_fn(*c_args)
            plan._last_entry = entry
            self.call_count += 1
            return outputs

        # Layout MISS: run full slow check; no table entry or array write on error!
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
        ) = self._run_slow_validation(bound, unwrapped, for_bind=False)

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
                    self.name,
                    rc,
                    slow_check=lambda: None,
                    buf_names=plan.buffer_names,
                    arrays=buf_arrays,
                    written_indices=plan.written_indices,
                )

        if layout_key is not None and direct_ok:
            cached_scalars: dict[str, Any] = {}
            for cp in self._c_params:
                if (
                    not cp.is_pointer
                    and cp.name in sizes
                    and cp.dtype.kind in ("i", "u")
                ):
                    cached_scalars[cp.name] = _DTYPE_NAME_TO_CTYPES[str(cp.dtype.name)](
                        int(sizes[cp.name])
                    )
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
            plan.register_fast_layout(
                new_entry, buf_arrays, key_scalar_vals, dummy_ptrs
            )

        self._c_fn(*c_args)
        self.call_count += 1
        return outputs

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
            f"CachedLoopyCKernel(name={self.name!r}, cache_hit={self.cache_hit}, "
            f"tier={self.cache_tier!r}, load_ms={self.load_time_ms:.2f})"
        )


def _build_loopy_contract(
    schedule: Any,
    *,
    static_inputs: Any,
    checking_once: Any,
    auto_check_once: bool,
) -> tuple[Any, frozenset[str], frozenset[str]]:
    term = schedule._term
    written = frozenset(stmt.assignee.array for stmt in term.stmts)
    param_names = set(term.param_names)

    once_names: set[str] = set()
    static_set: set[str] = set()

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
    static_set |= s_names
    once_names |= s_names | c_names
    if auto_check_once:
        ro = {n for n in param_names if n not in written}
        static_set |= ro
        once_names |= ro

    from loopty.backends.device_contract import CallContract

    contract = CallContract(dict(term.params), queue=None, once=once_names)
    return contract, frozenset(static_set), written


def compile_loopy_c_cached(
    schedule: Any,
    *,
    cache: bool = True,
    openmp: bool = True,
    native: bool = True,
    opt_level: int = 3,
    extra_flags: Sequence[str] = (),
    explicit_cc: str | None = None,
    check_soundness: bool = True,
    strict_soundness: bool | None = None,
    minimum_proof: str | None = None,
    certify: bool = False,
    verify_readback: bool | Literal["strict"] = False,
    static_inputs: Any = (),
    checking_once: Any = (),
    auto_check_once: bool = False,
    preset_record: Any = None,
) -> CachedLoopyCKernel:
    """Lower an affine ``Schedule`` via ``loopy`` and compile with ``c_cache``."""
    from loopty.backends.c_cache import compile_c_source_cached
    from loopty.backends.executor import _off_the_stack, _resolve
    from loopty.backends.lower import allows_contraction
    from loopty.backends.native_c import _called, parse_c_entrypoint
    from loopty.ir.term import ArrType
    from loopty.verify.decided import UndecidedBuild, basis_of, check_basis, strict
    from loopty.verify.isl_reading import declining
    from loopty.verify.proof_gate import proof_gate
    from loopty.verify.refusal import naming_the_fix

    if getattr(schedule._source, "is_generic", False):
        raise LoopyCCacheFallbackNeeded("Polymorphic generic DType schedule")
    if schedule.__dict__.get("_precision_runtime") is not None:
        raise LoopyCCacheFallbackNeeded("Mixed-precision runtime schedule")

    term = schedule._term
    if getattr(term, "checks", ()) or getattr(term, "tables", ()):
        raise LoopyCCacheFallbackNeeded("Runtime refusal checks or lookup tables")
    for _pname, typ in term.params:
        if isinstance(typ, ArrType) and (any(typ.ragged) or typ.domain is not None):
            raise LoopyCCacheFallbackNeeded(
                "Ragged or domain Arr parameters use Compiled runtime"
            )

    strict_ctx = (
        strict(strict_soundness)
        if strict_soundness is not None
        else contextlib.nullcontext()
    )

    evidence: list[str] = []
    basis: Any = None
    with strict_ctx:
        schedule.require_buildable()

        if check_soundness:
            try:
                basis = check_basis(
                    schedule,
                    checked_by_calls=False,
                    strict_soundness=strict_soundness,
                )
            except UndecidedBuild as exc:
                if not basis_of(schedule, checked_by_calls=True).open:
                    raise LoopyCCacheFallbackNeeded(
                        "runtime-checked in-bounds facts require Compiled runtime"
                    ) from exc
                raise
            from lanky.ledger import Status

            refuted_open = [f for f in basis.open if f.status is Status.REFUTED]
            if refuted_open:
                first = refuted_open[0]
                kind_note = (
                    "out-of-bounds array access"
                    if first.kind == "in-bounds"
                    else first.kind
                )
                raise ValueError(
                    f"Refused C compilation for {basis.name!r}: {kind_note} "
                    f"({first.statement}; {first.id})"
                )

            raw_traced = getattr(schedule, "_traced", None)
            from loopty.ir.term import Term
            from loopty.verify.decided import known_facts

            traced = raw_traced if isinstance(raw_traced, Term) else term
            assumed = tuple(getattr(schedule, "_assumptions", ()) or ())
            baseline = list(known_facts(traced, assumed))
            baseline.extend(
                f
                for f in schedule.facts()
                if getattr(f, "kind", None) == "assumption"
                and getattr(f, "status", None) is Status.ASSUMED
            )
            reason, weakest, _facts = proof_gate(
                schedule, baseline, minimum=minimum_proof
            )
            if reason is not None:
                raise ValueError(
                    f"proof_gate refused C compilation for {term.name!r} "
                    f"(weakest={weakest}): {reason}"
                )
            evidence.append("ISL-decided")

        if certify:
            cert = schedule.certify()
            is_certified = getattr(cert, "certified", None)
            if is_certified is None:
                is_certified = bool(cert)
            if not is_certified:
                raise RuntimeError(
                    f"L2 Lean certification did not certify every step: {cert}"
                )
            evidence.append("Lean-proved")

        # Lower and emit C99 via loopy.
        import loopy as lp

        _, unit, lowering, _ = _resolve(schedule, "c", running=False)
        unit, heap = _off_the_stack(unit, term)
        if heap:
            raise LoopyCCacheFallbackNeeded(
                "Heap-promoted temporaries use Compiled runtime"
            )
        with declining(), naming_the_fix(lowering):
            c_source = lp.generate_code_v2(unit).device_code()

    evidence.append("loopy-lowered")

    entry_name, c_params = parse_c_entrypoint(c_source)
    user_param_set = set(term.param_names)
    for cp in c_params:
        if cp.is_pointer and cp.name not in user_param_set:
            raise LoopyCCacheFallbackNeeded(
                f"Promoted temporary buffer {cp.name!r} uses Compiled runtime"
            )

    readback_report: Any = None
    plain_readback_report: Any = None
    if verify_readback:
        readback_report, plain_readback_report, rb_ev = _run_loopy_readback(
            schedule, c_source, verify_readback=verify_readback
        )
        evidence.extend(rb_ev)

    symbol, shim, argtypes = _called(entry_name, c_params)

    contract, static_set, written = _build_loopy_contract(
        schedule,
        static_inputs=static_inputs,
        checking_once=checking_once,
        auto_check_once=auto_check_once,
    )

    from loopty.backends.entry_check import build_entry_check_from_c_params
    from loopty.ir.size_conditions import assumed as _assumed_size_conds

    size_conditions = tuple(_assumed_size_conds(term, schedule.assumptions))
    cv_fn = getattr(getattr(schedule, "_source", None), "_effective_const_values", None)
    const_values = dict(cv_fn() or {}) if callable(cv_fn) else {}

    ec_artifact = build_entry_check_from_c_params(
        entry_name,
        c_params,
        term_params=dict(term.params),
        written_names=written,
        size_conditions=size_conditions,
        static_inputs=static_set,
        call_symbol=symbol,
        emit_trampoline=True,
    )
    compiled_source = c_source + shim + "\n" + ec_artifact.c_source

    fp_contract = allows_contraction(term)
    shared = compile_c_source_cached(
        compiled_source,
        entry_name=symbol,
        openmp=openmp,
        native=native,
        opt_level=opt_level,
        extra_flags=extra_flags,
        explicit_cc=explicit_cc,
        cache=cache,
        fp_contract=fp_contract,
    )

    return CachedLoopyCKernel(
        name=entry_name,
        c_source=c_source,
        shared=shared,
        c_params=c_params,
        argtypes=argtypes,
        user_param_names=tuple(term.param_names),
        term_params=dict(term.params),
        written_names=written,
        deferred_counts=tuple(getattr(term, "deferred_counts", ())),
        contract=contract,
        static_inputs=static_set,
        size_conditions=size_conditions,
        const_values=const_values,
        entry_check_artifact=ec_artifact,
        basis=basis,
        evidence=tuple(evidence),
        readback_report=readback_report,
        plain_readback_report=plain_readback_report,
        preset=preset_record,
    )
