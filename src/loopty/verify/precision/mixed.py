"""Mixed-precision schedule wrapper and ``cast_precision`` transform primitive.

Zero heavy top-level imports (preserves Loopty's lazy import boundary)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal

import numpy as np

from .codecs import quantize_tensor
from .spec import (
    PrecisionBudgetError,
    PrecisionPlan,
    PrecisionSpec,
    _check_min_n,
    _check_pos_finite,
    _fact_meta,
    _is_complex_spec,
    _json_float,
    _make_precision_budget_fact,
    get_precision_spec,
    recommend_precision,
)


def _resolve_accum_spec(
    storage_spec: PrecisionSpec,
    accum: str | PrecisionSpec | type[np.generic] | np.dtype | None,
) -> PrecisionSpec:
    return get_precision_spec(storage_spec.accum_fmt if accum is None else accum)


def _numpy_dtype_for_format(
    fmt_name: str, *, complex_mode: bool = False
) -> type[np.generic]:
    if complex_mode:
        return np.complex128 if fmt_name == "fp64" else np.complex64
    return {"fp64": np.float64, "fp16": np.float16}.get(fmt_name, np.float32)


def _extract_param_rw(term: Any) -> tuple[set[str], set[str], dict[str, Any]]:
    from loopty.ir.flow import statement_accesses

    reads: set[str] = set()
    writes: set[str] = set()
    param_types: dict[str, Any] = dict(term.params)
    for stmt in term.stmts:
        for arr_name, _indices, kind, _inames, _dom in statement_accesses(stmt, term):
            if arr_name not in param_types:
                continue
            if kind in ("write", "acc"):
                writes.add(arr_name)
            if kind != "write":
                reads.add(arr_name)
    return reads, writes, param_types


def _is_floating_or_complex_param(ptype: Any) -> bool:
    from loopty.ir.contract import native_storage
    from loopty.ir.term import ArrType

    elem = ptype.dtype if isinstance(ptype, ArrType) else ptype
    dt = native_storage(elem)
    if dt is None:
        try:
            dt = np.dtype(elem)
        except TypeError:
            return False
    return dt.kind in ("f", "c")


def _compiled_param_dtype(ptype: Any) -> np.dtype | None:
    from loopty.ir.contract import compiled_storage
    from loopty.ir.term import ArrType

    return compiled_storage(ptype.dtype if isinstance(ptype, ArrType) else ptype)


class MixedPrecisionCompiled:
    """Compiled callable returned by :meth:`MixedPrecisionSchedule.compiled`."""

    def __init__(
        self,
        mp_schedule: Any,
        compiled_fn: Any,
        *,
        queue: Any = None,
        per_array_specs: Mapping[str, PrecisionSpec] | None = None,
    ) -> None:
        self.mp_schedule = mp_schedule
        self._compiled = compiled_fn
        self._queue = queue
        self._per_array_specs: dict[str, PrecisionSpec] = dict(per_array_specs or {})
        self._term = mp_schedule.schedule.source.term
        self._reads, self._writes, self._param_types = _extract_param_rw(self._term)
        self._param_order = tuple(name for name, _ in self._term.params)
        self.last_overflow_count: int = 0
        self.last_underflow_count: int = 0
        self._c_bf16_lowering = (
            getattr(mp_schedule.schedule, "_c_bf16_lowering", None)
            if not mp_schedule.per_block_scale
            else None
        )
        self._c_bf16_compiled: Any = None

    def _get_c_bf16(
        self,
        *,
        native: bool = True,
        openmp: bool = True,
        extra_flags: Sequence[str] = (),
    ) -> Any:
        from loopty.backends.c_isa_simd import compile_c_bf16_linear

        if native and openmp and not extra_flags:
            if self._c_bf16_compiled is None:
                self._c_bf16_compiled = compile_c_bf16_linear(self._c_bf16_lowering)
            return self._c_bf16_compiled
        return compile_c_bf16_linear(
            self._c_bf16_lowering,
            native=native,
            openmp=openmp,
            extra_flags=extra_flags,
        )

    @property
    def c_bf16(self) -> Any:
        """Compiled native-C AVX-512 BF16 / portable callable, if active."""
        if self._c_bf16_lowering is None:
            return None
        return self._get_c_bf16()

    def compile_c(
        self,
        *,
        native: bool = True,
        openmp: bool = True,
        extra_flags: Sequence[str] = (),
    ) -> Any:
        """Compile native-C BF16 lowering with explicit ISA/OpenMP flags."""
        if self._c_bf16_lowering is None:
            raise ValueError(
                f"{self.mp_schedule.name!r} has no native-C BF16 linear lowering"
            )
        return self._get_c_bf16(
            native=native, openmp=openmp, extra_flags=extra_flags
        )

    def _bind_arguments(
        self, args: tuple[Any, ...], kwargs: Mapping[str, Any]
    ) -> dict[str, Any]:
        if len(args) > len(self._param_order):
            raise TypeError(
                f"{self.mp_schedule.name} takes at most {len(self._param_order)} "
                f"positional argument(s), got {len(args)}"
            )
        bound = dict(zip(self._param_order, args, strict=False))
        for name, val in kwargs.items():
            if name in bound:
                raise TypeError(
                    f"{self.mp_schedule.name} got multiple values for argument {name!r}"
                )
            bound[name] = val
        return bound

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if self._c_bf16_lowering is not None:
            self.last_overflow_count = self.last_underflow_count = 0
            return self._get_c_bf16()(*args, **kwargs)

        bound = self._bind_arguments(args, kwargs)
        mp = self.mp_schedule
        spec = mp.spec

        if mp.is_direct_compiled and not mp.per_block_scale:
            all_match = True
            for name, val in bound.items():
                ptype = self._param_types.get(name)
                if ptype is None or not _is_floating_or_complex_param(ptype):
                    continue
                want_dt = _compiled_param_dtype(ptype)
                if isinstance(val, np.ndarray) and want_dt is not None:
                    if val.dtype != want_dt:
                        all_match = False
                        break
            if all_match:
                self.last_overflow_count = self.last_underflow_count = 0
                return self._compiled(**bound)

        call_kwargs: dict[str, Any] = {}
        writebacks: list[tuple[str, np.ndarray, np.ndarray]] = []
        overflow_total = underflow_total = 0

        for name, val in bound.items():
            ptype = self._param_types.get(name)
            want_dt = (
                _compiled_param_dtype(ptype)
                if ptype is not None and _is_floating_or_complex_param(ptype)
                else None
            )
            if want_dt is None:
                call_kwargs[name] = val
                continue
            is_written = name in self._writes
            is_read = name in self._reads or not is_written
            arr_spec = self._per_array_specs.get(name, spec)
            if isinstance(val, np.ndarray):
                if is_read:
                    q = quantize_tensor(val, arr_spec, per_box_scale=mp.per_block_scale)
                    overflow_total += int(np.sum(np.isinf(q)))
                    underflow_total += int(np.sum((val != 0) & (q == 0)))
                    work = np.ascontiguousarray(q, dtype=want_dt)
                else:
                    # cells the kernel never writes keep the caller's values, in
                    # the storage format like the rest of the array
                    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                        work = np.array(val, dtype=want_dt, order="C")
                call_kwargs[name] = work
                if is_written:
                    writebacks.append((name, val, work))
            else:
                q_scalar = quantize_tensor(
                    np.asarray(val), arr_spec, per_box_scale=False
                )
                call_kwargs[name] = want_dt.type(q_scalar.item())

        result = self._compiled(**call_kwargs)
        for name, caller_arr, work_arr in writebacks:
            arr_spec = self._per_array_specs.get(name, spec)
            q_out = quantize_tensor(
                work_arr, arr_spec, per_box_scale=mp.per_block_scale
            )
            overflow_total += int(np.sum(np.isinf(q_out)))
            underflow_total += int(np.sum((work_arr != 0) & (q_out == 0)))
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                caller_arr[...] = q_out.astype(caller_arr.dtype, copy=False)

        self.last_overflow_count = overflow_total
        self.last_underflow_count = underflow_total
        return result


@dataclass(frozen=True)
class MixedPrecisionSchedule:
    """Checked mixed-precision schedule produced by :func:`cast_precision`."""

    schedule: Any
    spec: PrecisionSpec
    storage_fmt: str
    accum_fmt: str
    per_block_scale: bool
    eps: float | None
    cond_est: float
    n: int
    estimated_error: float
    budget_ok: bool
    is_specialized: bool
    is_direct_compiled: bool
    complex_mode: bool
    fact: Any
    target: str
    warnings: tuple[str, ...] = ()

    @property
    def name(self) -> str:
        src = getattr(self.schedule, "source", None)
        return getattr(src, "__name__", getattr(src, "qualname", "kernel"))

    def code(self) -> str:
        from loopty.backends.executor import emit_code

        return emit_code(self.schedule)

    def compiled(self, queue: Any = None) -> MixedPrecisionCompiled:
        return MixedPrecisionCompiled(self, self.schedule.compiled(queue), queue=queue)

    def summary(self) -> str:
        status = "OK" if self.budget_ok else "BUDGET EXCEEDED"
        lines = [
            f"### MixedPrecisionSchedule `{self.name}` ({status})",
            "",
            f"- **Format:** `{self.spec.name}` "
            f"(storage=`{self.storage_fmt}`, accum=`{self.accum_fmt}`)",
            f"- **Target:** `{self.target}` | **Specialized:** `{self.is_specialized}` "
            f"| **Per-Block Scale:** `{self.per_block_scale}`",
            f"- **Error Bound:** `{self.estimated_error:.3e}` "
            f"(eps=`{self.eps}`, cond_est=`{self.cond_est:.3e}`, n=`{self.n}`)",
            f"- **VRAM Savings vs FP64:** "
            f"`{self.spec.vram_savings_vs_fp64 * 100.0:.1f}%`",
        ]
        if self.warnings:
            lines.append("- **Warnings:** " + "; ".join(self.warnings))
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "format": self.spec.name,
            "storage_fmt": self.storage_fmt,
            "accum_fmt": self.accum_fmt,
            "per_block_scale": self.per_block_scale,
            "eps": _json_float(self.eps) if self.eps is not None else None,
            "cond_est": _json_float(self.cond_est),
            "n": self.n,
            "estimated_error": _json_float(self.estimated_error),
            "budget_ok": self.budget_ok,
            "is_specialized": self.is_specialized,
            "is_direct_compiled": self.is_direct_compiled,
            "complex_mode": self.complex_mode,
            "target": self.target,
            **_fact_meta(self.fact),
            "warnings": list(self.warnings),
        }


def cast_precision(
    kernel_or_sched: Any,
    *,
    storage: str | PrecisionSpec | PrecisionPlan | type[np.generic] | np.dtype = "fp32",
    accum: str | PrecisionSpec | type[np.generic] | np.dtype | None = None,
    per_block_scale: bool = False,
    eps: float | None = None,
    cond_est: float = 1.0,
    n: int = 64,
    strict: bool = True,
    target: str | None = None,
    max_abs_est: float | None = None,
    error_model: Literal["worst_case", "rms"] = "worst_case",
) -> MixedPrecisionSchedule:
    """Transform a Loopty ``@kernel`` or ``Schedule`` into a checked
    :class:`MixedPrecisionSchedule`.
    """
    from loopty.schedule import Schedule

    _check_min_n(n)
    _check_pos_finite(cond_est, "cond_est")
    if eps is not None:
        _check_pos_finite(eps, "eps")

    complex_mode = _is_complex_spec(storage)
    base_spec = get_precision_spec(storage)
    accum_spec = _resolve_accum_spec(base_spec, accum)
    if accum is not None and accum_spec.storage_fmt != base_spec.accum_fmt:
        effective_spec = replace(
            base_spec,
            name=f"{base_spec.storage_fmt}_{accum_spec.storage_fmt}acc",
            accum_fmt=accum_spec.storage_fmt,
            accum_unit_roundoff=accum_spec.unit_roundoff,
            is_ieee=base_spec.is_ieee and accum_spec.is_ieee,
        )
    else:
        effective_spec = base_spec

    resolved_scale = bool(
        per_block_scale
        or effective_spec.is_block_scaled
        or (isinstance(storage, PrecisionPlan) and storage.per_box_scale)
    )
    if isinstance(kernel_or_sched, Schedule):
        base_sched, base_source = kernel_or_sched, kernel_or_sched.source
        resolved_target = (target or kernel_or_sched.target).strip().lower()
    elif hasattr(kernel_or_sched, "term") or hasattr(kernel_or_sched, "specialize"):
        base_sched, base_source = None, kernel_or_sched
        resolved_target = (target or "c").strip().lower()
    else:
        raise TypeError(
            "cast_precision expects a Loopty @kernel or Schedule, "
            f"got {type(kernel_or_sched).__name__}"
        )

    owner_name = getattr(
        base_source, "__name__", getattr(base_source, "qualname", "kernel")
    )
    estimated_error = effective_spec.error_bound(
        n=n, cond_est=cond_est, error_model=error_model
    )
    violation_reasons: list[str] = []
    if eps is not None and (
        cond_est * effective_spec.unit_roundoff > eps or estimated_error > eps
    ):
        rec = recommend_precision(
            eps, n=n, cond_est=cond_est, target=resolved_target, error_model=error_model
        )
        violation_reasons.append(
            f"precision {effective_spec.name} violates budget eps={eps:.3e}: "
            f"cond_est*u={cond_est * effective_spec.unit_roundoff:.3e}, "
            f"Higham bound ({error_model})={estimated_error:.3e} "
            f"(n={n}, cond_est={cond_est:.3e}); recommended: {rec.name}"
        )
    if (
        max_abs_est is not None
        and not resolved_scale
        and max_abs_est > 0.5 * effective_spec.max_val
    ):
        violation_reasons.append(
            f"max_abs_est={max_abs_est:.3e} exceeds safe dynamic range "
            f"0.5 * {effective_spec.max_val:.3e} for unscaled {effective_spec.name}; "
            "enable per_block_scale=True or promote storage precision"
        )

    budget_ok = not violation_reasons
    fact = _make_precision_budget_fact(
        owner=owner_name, spec=effective_spec, eps=eps, n=n, cond_est=cond_est,
        estimated_error=estimated_error, per_box_scale=resolved_scale,
        target=resolved_target, passed=budget_ok, error_model=error_model,
        detail=f"cast:{effective_spec.name}:{resolved_target}:{error_model}",
    )
    if not budget_ok and strict:
        raise PrecisionBudgetError(
            "; ".join(violation_reasons), spec=effective_spec,
            estimated_error=estimated_error, eps=eps, fact=fact,
        )

    if (
        effective_spec.storage_fmt == "fp16"
        and effective_spec.accum_fmt == "fp16"
        and resolved_target == "cuda"
        and not complex_mode
    ):
        compile_np_dtype: type[np.generic] = np.float16
    else:
        compile_np_dtype = _numpy_dtype_for_format(
            effective_spec.accum_fmt, complex_mode=complex_mode
        )

    bindings: dict[Any, Any] = {}
    for dt in getattr(base_source, "unbound_type_params", ()):
        if dt.kind in (None, "floating", "inexact", "signed"):
            if dt.kind == "floating" and complex_mode:
                raise TypeError(
                    f"cannot cast floating-only DType({dt.name!r}) to complex"
                )
            bindings[dt] = compile_np_dtype
        elif dt.kind == "complex":
            bindings[dt] = _numpy_dtype_for_format(
                effective_spec.accum_fmt, complex_mode=True
            )

    is_specialized = bool(bindings)
    if base_sched is not None:
        sched = base_sched.specialize(bindings) if bindings else base_sched
        if resolved_target != sched.target:
            sched = sched.retarget(resolved_target)
    else:
        src = base_source.specialize(bindings) if bindings else base_source
        sched = Schedule(src, target=resolved_target)

    is_direct_compiled = (
        is_specialized
        and not resolved_scale
        and effective_spec.storage_fmt == effective_spec.compute_fmt
        and effective_spec.storage_fmt == effective_spec.accum_fmt
        and effective_spec.storage_fmt in ("fp64", "fp32", "fp16")
    )
    return MixedPrecisionSchedule(
        schedule=sched, spec=effective_spec,
        storage_fmt=effective_spec.storage_fmt, accum_fmt=effective_spec.accum_fmt,
        per_block_scale=resolved_scale, eps=eps, cond_est=float(cond_est),
        n=int(n), estimated_error=estimated_error, budget_ok=budget_ok,
        is_specialized=is_specialized, is_direct_compiled=is_direct_compiled,
        complex_mode=complex_mode, fact=fact, target=resolved_target,
        warnings=tuple(violation_reasons),
    )
