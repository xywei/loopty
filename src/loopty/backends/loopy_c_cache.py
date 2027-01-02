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
import threading
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from loopty.backends._checked_call_gate import CheckedCallGate
from loopty.backends._lir_call_plan import _build_term_contract, _CachedCKernelMixin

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
    fn = getattr(schedule, "_untagged_for_readback", None)
    if callable(fn):
        return fn()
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


class CachedLoopyCKernel(_CachedCKernelMixin):
    """Disk-cached ``ctypes`` callable for a ``loopy``-lowered affine ``Schedule``.

    Enforces full runtime :func:`~loopty.ir.contract.check_arguments` (exact
    ``ndim``, symbolic & concrete axis shapes, dtypes, aliasing, contiguity,
    and refined ``Fin``/``Nat`` bounds) on every call before invoking C.
    """

    backend: str = "loopy"
    _contract_uses_bound: bool = True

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
        bounds_checker: Any = None,
        call_gate: CheckedCallGate | None = None,
        diagnostics: Any = None,
        precision_floor: float | None = None,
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
        self._call_gate = (
            call_gate
            if call_gate is not None
            else CheckedCallGate.for_compiled_kernel(
                name,
                size_conditions=self._size_conditions,
                bounds_checker=bounds_checker,
            )
        )
        self._bounds_checker = self._call_gate.bounds_checker
        self.call_count: int = 0
        from loopty.diagnostics import build_kernel_diagnostics

        self.diagnostics = (
            diagnostics
            if diagnostics is not None
            else build_kernel_diagnostics(
                kernel_name=name,
                backend="loopy_c",
                compiler=shared.compiler_id.split("|", 1)[0],
                compile_flags=shared.compile_flags,
                compile_time_ms=shared.load_time_ms,
                config=shared.diagnostics_config,
                source_path=shared.source_path,
                binary_path=shared.so_path,
                compiler_stderr=shared.compiler_stderr,
                evidence=self.evidence,
                precision_floor=precision_floor,
                cache_hit=shared.cache_hit,
                cache_tier=shared.cache_tier,
            )
        )
        self._record_telemetry = (
            self.diagnostics.telemetry if self.diagnostics.telemetry.enabled else None
        )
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

        from loopty.backends.native_c import _DTYPE_NAME_TO_CTYPES

        param_meta: list[tuple[str, bool, str, Any, bool]] = []
        buf_names: list[str] = []
        buf_dtypes: list[str] = []
        buf_c_positions: list[int] = []
        size_scalar_user_params: list[str] = []
        c_pos = 0
        for cp in self._c_params:
            dt_name = str(cp.dtype.name)
            if cp.is_pointer:
                ctype: Any = ctypes.c_void_p
                buf_names.append(cp.name)
                buf_dtypes.append(dt_name)
                buf_c_positions.append(c_pos)
                c_pos += 1
            elif dt_name in ("complex64", "complex128"):
                ctype = ctypes.c_float if dt_name == "complex64" else ctypes.c_double
                c_pos += 2
            elif dt_name == "bool":
                ctype = ctypes.c_bool
                c_pos += 1
            else:
                ctype = _DTYPE_NAME_TO_CTYPES.get(dt_name, ctypes.c_double)
                if dt_name.startswith(("int", "uint")):
                    size_scalar_user_params.append(cp.name)
                c_pos += 1
            param_meta.append(
                (
                    cp.name,
                    bool(cp.is_pointer),
                    dt_name,
                    ctype,
                    cp.name not in self._written_names,
                )
            )
        self._param_meta = tuple(param_meta)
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
        self._fast_try_call = self._call_gate.fast_try_call_for(self._call_plan)

        self.__signature__ = inspect.Signature(
            [
                inspect.Parameter(pname, inspect.Parameter.POSITIONAL_OR_KEYWORD)
                for pname in self._user_param_names
            ]
        )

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
        clone = CachedLoopyCKernel(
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
            bounds_checker=self._bounds_checker,
            call_gate=self._call_gate,
            diagnostics=self.diagnostics,
        )
        clone.__dict__["_built_from"] = self.__dict__.get("_built_from")
        return clone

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
        self._call_gate.check_size_conditions(sizes)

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


def _build_loopy_contract(
    schedule: Any,
    *,
    static_inputs: Any,
    checking_once: Any,
    auto_check_once: bool,
) -> tuple[Any, frozenset[str], frozenset[str]]:
    return _build_term_contract(
        schedule,
        static_inputs=static_inputs,
        checking_once=checking_once,
        auto_check_once=auto_check_once,
    )


_LOOPY_ARTIFACT_LOCK = threading.Lock()
_LOOPY_ARTIFACT_CACHE: OrderedDict[Any, tuple[Any, dict[str, Any]]] = OrderedDict()
_LOOPY_ARTIFACT_CACHE_MAX = 64
_LOOPY_CLEAR_HOOK_REGISTERED = False


def _clear_loopy_artifact_cache() -> None:
    with _LOOPY_ARTIFACT_LOCK:
        _LOOPY_ARTIFACT_CACHE.clear()


def _freeze_for_key(obj: Any) -> Any:
    if isinstance(obj, dict):
        return tuple(sorted((k, _freeze_for_key(v)) for k, v in obj.items()))
    if isinstance(obj, list):
        return tuple(_freeze_for_key(x) for x in obj)
    if isinstance(obj, tuple):
        return tuple(_freeze_for_key(x) for x in obj)
    if isinstance(obj, set):
        return frozenset(_freeze_for_key(x) for x in obj)
    return obj


def _loopy_artifact_cache_key(
    schedule: Any,
    term: Any,
    *,
    strict_soundness: bool | None,
    check_soundness: bool,
    minimum_proof: str | None,
    certify: bool,
    verify_readback: bool | Literal["strict"],
    static_set: frozenset[str],
    written: frozenset[str],
    const_values: Mapping[str, Any],
) -> Any | None:
    """Build a strict soundness-preserving cache key, or ``None`` if unhashable."""
    from loopty.verify.decided import _WAIVERS, strict_mode

    try:
        layouts = schedule.__dict__.get("_layouts")
        layouts_key = _freeze_for_key(layouts) if layouts else ()
        sizes = schedule.__dict__.get("_sizes")
        sizes_key = _freeze_for_key(sizes) if sizes else ()
        waivers = schedule.__dict__.get("_waivers")
        waivers_key = _freeze_for_key(waivers) if waivers else ()
        tags = schedule.__dict__.get("_tags")
        tags_key = _freeze_for_key(tags) if tags else ()
        ambient_waivers = tuple(sorted(_WAIVERS.get().items()))
        key = (
            id(term),
            _freeze_for_key(getattr(schedule, "_steps", ())),
            getattr(schedule, "_target", None),
            layouts_key,
            sizes_key,
            _freeze_for_key(getattr(schedule, "_assumptions", ()) or ()),
            waivers_key,
            tags_key,
            _freeze_for_key(schedule.__dict__.get("_gone", ())),
            schedule.__dict__.get("_blocks") is not None,
            schedule.__dict__.get("_strict_soundness"),
            strict_soundness,
            strict_mode(),
            ambient_waivers,
            bool(check_soundness),
            minimum_proof,
            bool(certify),
            verify_readback,
            static_set,
            written,
            _freeze_for_key(const_values),
            bool(getattr(schedule, "ftz_enabled", False)),
            tuple(
                getattr(q, "provenance_tag", str(q))
                for q in getattr(schedule, "_quirks", ())
            ),
        )
        hash(key)
        return key
    except TypeError:
        return None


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
    diagnostics: Any = None,
) -> CachedLoopyCKernel:
    """Lower an affine ``Schedule`` via ``loopy`` and compile with ``c_cache``."""
    global _LOOPY_CLEAR_HOOK_REGISTERED
    from loopty.backends.c_cache import (
        _MEMORY_CLEAR_HOOKS,
        _cache_disabled,
        compile_c_source_cached,
    )
    from loopty.backends.executor import _off_the_stack, _resolve
    from loopty.backends.lower import allows_contraction
    from loopty.backends.native_c import _called, parse_c_entrypoint
    from loopty.ir.term import ArrType
    from loopty.verify.decided import (
        UndecidedBuild,
        basis_of,
        check_basis,
        refuse_refuted_basis,
        strict,
    )
    from loopty.verify.isl_reading import declining
    from loopty.verify.proof_gate import proof_gate
    from loopty.verify.refusal import naming_the_fix

    if not _LOOPY_CLEAR_HOOK_REGISTERED:
        _MEMORY_CLEAR_HOOKS.append(_clear_loopy_artifact_cache)
        _LOOPY_CLEAR_HOOK_REGISTERED = True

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

    contract, static_set, written = _build_loopy_contract(
        schedule,
        static_inputs=static_inputs,
        checking_once=checking_once,
        auto_check_once=auto_check_once,
    )
    cv_fn = getattr(getattr(schedule, "_source", None), "_effective_const_values", None)
    const_values = dict(cv_fn() or {}) if callable(cv_fn) else {}

    if check_soundness:
        from loopty.verify.tolerance_claim import check_claim

        check_claim(schedule)  # here too, since kept code is returned first

    artifact_key: Any = None
    if cache and not _cache_disabled():
        artifact_key = _loopy_artifact_cache_key(
            schedule,
            term,
            strict_soundness=strict_soundness,
            check_soundness=check_soundness,
            minimum_proof=minimum_proof,
            certify=certify,
            verify_readback=verify_readback,
            static_set=static_set,
            written=written,
            const_values=const_values,
        )
        if artifact_key is not None:
            art: dict[str, Any] | None = None
            with _LOOPY_ARTIFACT_LOCK:
                hit = _LOOPY_ARTIFACT_CACHE.get(artifact_key)
                if hit is not None and hit[0] is term:
                    _LOOPY_ARTIFACT_CACHE.move_to_end(artifact_key)
                    art = hit[1]
            if art is not None:
                shared = compile_c_source_cached(
                    art["compiled_source"],
                    entry_name=art["symbol"],
                    openmp=openmp,
                    native=native,
                    opt_level=opt_level,
                    extra_flags=extra_flags,
                    explicit_cc=explicit_cc,
                    cache=cache,
                    fp_contract=art["fp_contract"],
                    diagnostics=diagnostics,
                )
                from loopty.diagnostics import extract_schedule_precision_floor

                return CachedLoopyCKernel(
                    name=art["entry_name"],
                    c_source=art["c_source"],
                    shared=shared,
                    c_params=art["c_params"],
                    argtypes=art["argtypes"],
                    user_param_names=tuple(term.param_names),
                    term_params=dict(term.params),
                    written_names=written,
                    deferred_counts=tuple(getattr(term, "deferred_counts", ())),
                    contract=contract,
                    static_inputs=static_set,
                    size_conditions=art["size_conditions"],
                    const_values=const_values,
                    entry_check_artifact=art["ec_artifact"],
                    basis=art["basis"],
                    evidence=art["evidence"],
                    readback_report=art["readback_report"],
                    plain_readback_report=art["plain_readback_report"],
                    preset=preset_record,
                    bounds_checker=art.get("bounds_checker"),
                    precision_floor=extract_schedule_precision_floor(schedule),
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
                refuse_refuted_basis(exc.basis, context="C compilation")
                if not basis_of(schedule, checked_by_calls=True).open:
                    raise LoopyCCacheFallbackNeeded(
                        "runtime-checked in-bounds facts require Compiled runtime"
                    ) from exc
                raise
            from lanky.ledger import Status

            refuse_refuted_basis(basis, context="C compilation")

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
            from loopty.schedule.certificate.certify import lean_proved_certificate

            cert = schedule.certify()
            is_certified = getattr(cert, "certified", None)
            if is_certified is None:
                is_certified = bool(cert)
            if not is_certified:
                raise RuntimeError(
                    f"L2 Lean certification did not certify every step: {cert}"
                )
            if lean_proved_certificate(cert):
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
    known_scalar_set = user_param_set | set(term.sizes)
    for cp in c_params:
        if cp.is_pointer and cp.name not in user_param_set:
            raise LoopyCCacheFallbackNeeded(
                f"Promoted temporary buffer {cp.name!r} uses Compiled runtime"
            )
        if not cp.is_pointer and cp.name not in known_scalar_set:
            raise LoopyCCacheFallbackNeeded(
                f"Synthetic scalar parameter {cp.name!r} uses Compiled runtime"
            )

    readback_report: Any = None
    plain_readback_report: Any = None
    if verify_readback:
        readback_report, plain_readback_report, rb_ev = _run_loopy_readback(
            schedule, c_source, verify_readback=verify_readback
        )
        evidence.extend(rb_ev)

    if getattr(schedule, "ftz_enabled", False):
        from loopty.ir.lir._ftz_c import FTZ_EVIDENCE_LABEL, wrap_c_ftz_daz

        c_source = wrap_c_ftz_daz(c_source, entry_name=entry_name)
        if FTZ_EVIDENCE_LABEL not in evidence:
            evidence.append(FTZ_EVIDENCE_LABEL)

    sched_quirks = tuple(getattr(schedule, "_quirks", ()))
    if sched_quirks:
        from loopty.ir.compiler_hints import (
            apply_compiler_hints_to_source,
            collect_compiler_hint_cflags,
            compiler_hint_provenance,
        )

        transformed_c = apply_compiler_hints_to_source(
            c_source, sched_quirks, target="c"
        )
        if transformed_c != c_source:
            c_source = transformed_c
            entry_name, c_params = parse_c_entrypoint(c_source)
        hint_flags = collect_compiler_hint_cflags(sched_quirks, target="c")
        if hint_flags:
            extra_flags = (*extra_flags, *hint_flags)
        for tag in compiler_hint_provenance(sched_quirks):
            if tag not in evidence:
                evidence.append(tag)

    symbol, shim, argtypes = _called(entry_name, c_params)

    from loopty.backends.entry_check import build_entry_check_from_c_params
    from loopty.ir.size_conditions import assumed as _assumed_size_conds

    size_conditions = tuple(_assumed_size_conds(term, schedule.assumptions))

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
        diagnostics=diagnostics,
    )

    from loopty.backends._runtime_bounds import build_runtime_bounds_checker
    from loopty.diagnostics import extract_schedule_precision_floor

    bounds_checker = build_runtime_bounds_checker(schedule, basis)

    if artifact_key is not None:
        with _LOOPY_ARTIFACT_LOCK:
            _LOOPY_ARTIFACT_CACHE[artifact_key] = (
                term,
                {
                    "entry_name": entry_name,
                    "c_source": c_source,
                    "c_params": c_params,
                    "argtypes": argtypes,
                    "symbol": symbol,
                    "compiled_source": compiled_source,
                    "ec_artifact": ec_artifact,
                    "size_conditions": size_conditions,
                    "basis": basis,
                    "evidence": tuple(evidence),
                    "readback_report": readback_report,
                    "plain_readback_report": plain_readback_report,
                    "fp_contract": fp_contract,
                    "bounds_checker": bounds_checker,
                },
            )
            _LOOPY_ARTIFACT_CACHE.move_to_end(artifact_key)
            while len(_LOOPY_ARTIFACT_CACHE) > _LOOPY_ARTIFACT_CACHE_MAX:
                _LOOPY_ARTIFACT_CACHE.popitem(last=False)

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
        bounds_checker=bounds_checker,
        precision_floor=extract_schedule_precision_floor(schedule),
    )
