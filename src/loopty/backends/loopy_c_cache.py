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
        self._c_param_names = frozenset(p.name for p in self._c_params)
        self._allowed_kw_names = (
            frozenset(self._user_param_names) | self._c_param_names
        )

        fn = shared.fn
        fn.restype = None
        fn.argtypes = self._argtypes
        self._c_fn = fn

        self.__signature__ = inspect.Signature(
            [
                inspect.Parameter(pname, inspect.Parameter.POSITIONAL_OR_KEYWORD)
                for pname in self._user_param_names
            ]
        )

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

    def __call__(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        import numpy as np

        from loopty.backends.native_c import _DTYPE_NAME_TO_CTYPES
        from loopty.ir.contract import check_arguments, resolve_sizes
        from loopty.ir.term import ArrType

        bound = self._bind_args(args, kwargs)

        # Ensure every declared user parameter is supplied before contract checks.
        for pname in self._user_param_names:
            if pname not in bound:
                raise TypeError(
                    f"{self.name}() missing required argument {pname!r}"
                )

        # Validate full runtime contract (exact ndim, shape, symbolic sizes,
        # aliasing, writeability, refined Fin/Nat/Index/Bool bounds) BEFORE C!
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

        # Unwrap loopty Arr wrappers to contiguous NumPy buffers.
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

        sizes = resolve_sizes(self._term_params, supplied)

        c_args: list[Any] = []
        keepalive: list[Any] = []
        outputs: dict[str, Any] = {}

        for cp in self._c_params:
            pname = cp.name
            want_dt = np.dtype(cp.dtype)
            if cp.is_pointer:
                if pname not in unwrapped:
                    raise TypeError(
                        f"{self.name}() missing required buffer argument {pname!r}"
                    )
                arr = unwrapped[pname]
                if not isinstance(arr, np.ndarray):
                    arr = np.asarray(arr, dtype=want_dt)
                readonly = cp.is_const or pname not in self._written_names
                if arr.dtype != want_dt:
                    if not readonly:
                        raise TypeError(
                            f"{self.name}(): output buffer {pname!r} has dtype "
                            f"{arr.dtype}, expected {want_dt}"
                        )
                    arr = np.ascontiguousarray(arr, dtype=want_dt)
                    keepalive.append(arr)
                elif not arr.flags.c_contiguous:
                    if not readonly:
                        raise ValueError(
                            f"{self.name}(): output buffer {pname!r} must be "
                            "C-contiguous"
                        )
                    arr = np.ascontiguousarray(arr)
                    keepalive.append(arr)
                elif not readonly and not arr.flags.writeable:
                    raise ValueError(
                        f"{self.name}(): output buffer {pname!r} must be writeable"
                    )
                ptr = (
                    _dummy_ptr(want_dt.name)
                    if arr.size == 0
                    else int(arr.ctypes.data)
                )
                c_args.append(ctypes.c_void_p(ptr))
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
                elif dt_name == "bool":
                    c_args.append(ctypes.c_bool(bool(val)))
                elif dt_name == "float16":
                    bits = int(np.float16(val).view(np.uint16))
                    c_args.append(ctypes.c_uint16(bits))
                elif want_dt.kind in ("i", "u"):
                    ctype = _DTYPE_NAME_TO_CTYPES[dt_name]
                    c_args.append(ctype(int(val)))
                else:
                    ctype = _DTYPE_NAME_TO_CTYPES[dt_name]
                    c_args.append(ctype(float(val)))

        # Also include any written output array omitted by loopy (e.g. dead/zero-size).
        for wname in self._written_names:
            if wname not in outputs and wname in unwrapped:
                wval = unwrapped[wname]
                if isinstance(self._term_params.get(wname), ArrType):
                    outputs[wname] = wval

        self._c_fn(*c_args)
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

    if not once_names:
        return None, frozenset(static_set), written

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
            baseline = known_facts(traced, assumed)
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
    compiled_source = c_source + shim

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

    contract, static_set, written = _build_loopy_contract(
        schedule,
        static_inputs=static_inputs,
        checking_once=checking_once,
        auto_check_once=auto_check_once,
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
        basis=basis,
        evidence=tuple(evidence),
        readback_report=readback_report,
        plain_readback_report=plain_readback_report,
        preset=preset_record,
    )
