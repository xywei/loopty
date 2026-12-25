"""Numerical parity verification and unified code/memory/occupancy inspection."""

from __future__ import annotations

import inspect as pyinspect
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from loopty.backends.protocol import get_target_caps

if TYPE_CHECKING:
    from loopty.perf.cost_model import CostModelReport

__all__ = [
    "InspectReport",
    "OutputParity",
    "ParityReport",
    "check_against_native",
    "compare_arrays",
    "inspect",
    "inspect_schedule",
]


# {{{ Numerical parity verification


@dataclass(frozen=True)
class OutputParity:
    """Comparison summary for one output array against the native reference."""

    name: str
    ok: bool
    max_abs_err: float
    max_rel_err: float
    worst_index: tuple[int, ...]
    got_at_worst: Any
    want_at_worst: Any
    got_nans: int
    got_infs: int
    want_nans: int
    want_infs: int
    exactness: str = ""
    shape_got: tuple[int, ...] = ()
    shape_want: tuple[int, ...] = ()

    def __str__(self) -> str:
        status = "PASS" if self.ok else "FAIL"
        if self.shape_got != self.shape_want:
            return (
                f"  {self.name}: {status} "
                f"(shape mismatch: got {self.shape_got}, want {self.shape_want})"
            )
        flags = [
            *(
                [f"NaNs got={self.got_nans}/want={self.want_nans}"]
                if (self.got_nans or self.want_nans)
                else []
            ),
            *(
                [f"Infs got={self.got_infs}/want={self.want_infs}"]
                if (self.got_infs or self.want_infs)
                else []
            ),
        ]
        flag_s = f" [{', '.join(flags)}]" if flags else ""
        idx_s = (
            f" at {self.worst_index} "
            f"(got={self.got_at_worst!r}, want={self.want_at_worst!r})"
            if self.worst_index
            else ""
        )
        ex_s = f" ({self.exactness})" if self.exactness else ""
        return (
            f"  {self.name}: {status}{ex_s} max_abs={self.max_abs_err:.3e}, "
            f"max_rel={self.max_rel_err:.3e}{idx_s}{flag_s}"
        )


@dataclass(frozen=True)
class ParityReport:
    """Numerical parity report comparing compiled execution against native Python."""

    kernel_name: str
    target: str
    outputs: dict[str, OutputParity]

    @property
    def ok(self) -> bool:
        return all(out.ok for out in self.outputs.values())

    def __bool__(self) -> bool:
        return self.ok

    def raise_if_failed(self) -> ParityReport:
        if not self.ok:
            raise AssertionError(str(self))
        return self

    def __str__(self) -> str:
        header = (
            f"ParityReport({self.kernel_name}, target={self.target}): "
            f"{'PASS' if self.ok else 'FAIL'}"
        )
        if not self.outputs:
            return f"{header}\n  (no outputs)"
        return "\n".join([header, *(str(out) for out in self.outputs.values())])


def _count_nonfinite(arr: np.ndarray) -> tuple[int, int]:
    if arr.dtype.kind not in "fc" or arr.size == 0:
        return 0, 0
    return int(np.count_nonzero(np.isnan(arr))), int(np.count_nonzero(np.isinf(arr)))


def compare_arrays(
    name: str,
    got: Any,
    want: Any,
    *,
    exactness: str = "",
    rtol: float | None = None,
    atol: float | None = None,
) -> OutputParity:
    """Compare two arrays into an :class:`OutputParity` with exact worst index."""
    from loopty.verify.tolerance import TOLERANCE, TOLERANCE_FLOOR, disagreement

    got_arr, want_arr = np.asarray(got), np.asarray(want)
    got_nans, got_infs = _count_nonfinite(got_arr)
    want_nans, want_infs = _count_nonfinite(want_arr)

    if got_arr.shape != want_arr.shape or want_arr.size == 0:
        same_shape = got_arr.shape == want_arr.shape
        return OutputParity(
            name=name,
            ok=same_shape,
            max_abs_err=0.0 if same_shape else float("inf"),
            max_rel_err=0.0 if same_shape else float("inf"),
            worst_index=(),
            got_at_worst=None,
            want_at_worst=None,
            got_nans=got_nans,
            got_infs=got_infs,
            want_nans=want_nans,
            want_infs=want_infs,
            exactness=exactness,
            shape_got=tuple(got_arr.shape),
            shape_want=tuple(want_arr.shape),
        )

    common = np.result_type(got_arr, want_arr)
    g, w = got_arr.astype(common, copy=False), want_arr.astype(common, copy=False)
    flat_g, flat_w = g.reshape(-1), w.reshape(-1)
    use_custom = rtol is not None or atol is not None
    eff_ex = exactness or "approx"

    if not use_custom:
        differs = np.asarray(disagreement(g, w, eff_ex)).reshape(-1)
        eps = TOLERANCE.get(eff_ex, 1e-6)
        rtol_eff, atol_eff = eps, eps * TOLERANCE_FLOOR
    else:
        rtol_eff, atol_eff = (
            0.0 if rtol is None else float(rtol),
            0.0 if atol is None else float(atol),
        )
        if common.kind not in "fc":
            differs = np.asarray(flat_g != flat_w, dtype=bool)
        else:
            parts = [
                np.stack([s.real, s.imag], axis=-1)
                if s.dtype.kind == "c"
                else s[..., np.newaxis]
                for s in (flat_g, flat_w)
            ]
            both_nan = np.isnan(parts[0]) & np.isnan(parts[1])
            with np.errstate(invalid="ignore", over="ignore"):
                matched = np.all((parts[0] == parts[1]) | both_nan, axis=-1)
                near = np.isfinite(flat_w) & (
                    np.abs(flat_g - flat_w) <= atol_eff + rtol_eff * np.abs(flat_w)
                )
            differs = ~(matched | near)

    ok = not bool(differs.any())
    finite = (
        (np.isfinite(flat_g) & np.isfinite(flat_w))
        if common.kind in "fc"
        else np.ones(flat_g.shape, dtype=bool)
    )
    with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
        abs_diff = (
            np.abs(flat_g - flat_w)
            if common.kind in "fc"
            else np.abs(flat_g.astype(np.float64) - flat_w.astype(np.float64))
        )
        want_mag = np.abs(flat_w).astype(np.float64)
        allowed = atol_eff + rtol_eff * want_mag
        rel_diff = np.where(
            abs_diff == 0.0, 0.0, np.where(want_mag > 0.0, abs_diff / want_mag, np.inf)
        )

    unmatched_nf = np.flatnonzero(differs & ~finite)
    if unmatched_nf.size > 0:
        flat_idx, max_abs, max_rel = int(unmatched_nf[0]), float("inf"), float("inf")
    elif finite.any():
        fin_idx = np.flatnonzero(finite)
        fin_abs, fin_allowed = abs_diff[finite], allowed[finite]
        max_abs, max_rel = float(np.max(fin_abs)), float(np.max(rel_diff[finite]))
        if not use_custom and eff_ex == "exact":
            if max_abs > 0.0:
                flat_idx = int(fin_idx[int(np.argmax(fin_abs))])
            elif differs.any():
                flat_idx = int(np.flatnonzero(differs)[0])
            else:
                flat_idx = int(fin_idx[0])
        else:
            ratio = np.divide(
                fin_abs,
                fin_allowed,
                out=np.where(fin_abs > 0, np.inf, 0.0).astype(float),
                where=fin_allowed > 0,
            )
            tied = np.flatnonzero(ratio == ratio.max())
            flat_idx = int(fin_idx[int(tied[int(np.argmax(fin_abs[tied]))])])
    else:
        flat_idx, max_abs, max_rel = 0, 0.0, 0.0

    return OutputParity(
        name=name,
        ok=ok,
        max_abs_err=max_abs,
        max_rel_err=max_rel,
        worst_index=tuple(int(i) for i in np.unravel_index(flat_idx, got_arr.shape)),
        got_at_worst=got_arr.reshape(-1)[flat_idx].item(),
        want_at_worst=want_arr.reshape(-1)[flat_idx].item(),
        got_nans=got_nans,
        got_infs=got_infs,
        want_nans=want_nans,
        want_infs=want_infs,
        exactness="" if use_custom else eff_ex,
        shape_got=tuple(got_arr.shape),
        shape_want=tuple(want_arr.shape),
    )


def _unwrap_native_callable(obj: Any) -> Any:
    from loopty.ir.kernel import Kernel, Program

    cur, seen = obj, set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, Kernel | Program):
            return cur
        nxt = getattr(cur, "_schedule", None)
        if nxt is not None and nxt is not cur:
            cur = nxt
            continue
        cur = getattr(cur, "source", None) or getattr(cur, "_source", None)
    raise TypeError(
        f"Cannot locate a native Python kernel/program callable for {obj!r}. "
        "check_against_native requires a Schedule or Compiled "
        "built from a @kernel or @program."
    )


def _infer_queue_from_args(args_map: Mapping[str, Any]) -> Any:
    from loopty.backends.compiled import Rows, on_a_device

    for val in args_map.values():
        arr = val.values if isinstance(val, Rows) else val
        if on_a_device(arr) and (q := getattr(arr, "queue", None)) is not None:
            return q
    return None


def _host_buf(arr: Any, queue: Any) -> np.ndarray:
    from loopty.backends.compiled import on_a_device

    return arr.get(queue=queue).copy() if on_a_device(arr) else np.array(arr, copy=True)


def _to_host_copy(value: Any, queue: Any = None) -> Any:
    from loopty.backends.compiled import Rows, on_a_device
    from loopty.backends.executor import _copy
    from loopty.ir.arr import Arr

    if isinstance(value, Rows):
        return Arr(_host_buf(value.values, queue), _host_buf(value.offsets, queue))
    if on_a_device(value):
        return value.get(queue=queue).copy()
    if isinstance(value, np.ndarray):
        return value.copy()
    return _copy(value)


def _copy_for_compiled(
    value: Any, *, target: str, queue: Any = None, offsets_dtype: np.dtype | None = None
) -> Any:
    from loopty.backends.compiled import Rows, on_a_device
    from loopty.backends.executor import _copy
    from loopty.ir.arr import Arr

    if get_target_caps(target).requires_queue:
        import pyopencl.array as cla

        def _copy_dev(arr: Any) -> Any:
            return cla.to_device(queue, _host_buf(arr, queue))

        if isinstance(value, Rows):
            return Rows(_copy_dev(value.values), offsets=_copy_dev(value.offsets))
        if isinstance(value, Arr):
            if value.is_ragged:
                offs = value.offsets
                if offsets_dtype is not None and np.dtype(offs.dtype) != offsets_dtype:
                    offs = np.asarray(offs, dtype=offsets_dtype)
                return Rows(_copy_dev(value.numpy()), offsets=_copy_dev(offs))
            return _copy_dev(value.numpy())
        return (
            _copy_dev(value)
            if (on_a_device(value) or isinstance(value, np.ndarray))
            else value
        )

    if isinstance(value, Rows):
        offs = _host_buf(value.offsets, queue)
        if offsets_dtype is not None and np.dtype(offs.dtype) != offsets_dtype:
            offs = np.asarray(offs, dtype=offsets_dtype)
        return Rows(_host_buf(value.values, queue), offsets=offs)
    if on_a_device(value):
        return value.get(queue=queue).copy()
    if (
        isinstance(value, Arr)
        and value.is_ragged
        and offsets_dtype is not None
        and np.dtype(value.offsets.dtype) != offsets_dtype
    ):
        return Rows(
            np.array(value.numpy(), copy=True),
            offsets=np.asarray(value.offsets, dtype=offsets_dtype),
        )
    return value.copy() if isinstance(value, np.ndarray) else _copy(value)


def _extract_host_output(value: Any, queue: Any = None) -> np.ndarray:
    from loopty.backends.compiled import Rows, on_a_device
    from loopty.ir.arr import Arr

    if isinstance(value, Rows):
        return (
            value.values.get(queue=queue)
            if on_a_device(value.values)
            else np.asarray(value.values)
        )
    if on_a_device(value):
        return value.get(queue=queue)
    if isinstance(value, Arr):
        return np.asarray(value.cells() if value.domain is not None else value.numpy())
    return np.asarray(value)


def check_against_native(
    obj: Any,
    *args: Any,
    queue: Any = None,
    rtol: float | None = None,
    atol: float | None = None,
    strict: bool = False,
    **kwargs: Any,
) -> ParityReport:
    """Run ``obj`` (Schedule or Compiled) and its native Python reference on copies."""
    from loopty.backends.compiled import (
        AdaptiveCompiled,
        Compiled,
        PolymorphicCompiled,
        _bind_positional_args,
        _positional_names,
    )
    from loopty.backends.executor import exactness_of_output, process_queue
    from loopty.pipeline.launches import (
        _MultiPhaseCompiled,
        _PolymorphicMultiPhaseCompiled,
    )
    from loopty.schedule import Schedule
    from loopty.schedule.split_complex import SplitComplexCompiled

    native_fn = _unwrap_native_callable(obj)
    whole: Mapping[str, str] = {}
    if isinstance(obj, Schedule):
        target, source = obj.target, obj.source
        is_generic = getattr(source, "is_generic", False)
        pos_names = (
            _positional_names(source)
            if is_generic
            else tuple(n for n, _ in obj.term.params)
        )
        display_name = source.qualname if is_generic else obj.term.name
    elif isinstance(obj, PolymorphicCompiled | _PolymorphicMultiPhaseCompiled):
        target, source, is_generic, pos_names, display_name = (
            obj.target,
            obj._source,
            True,
            obj._pos_names,
            obj._source.qualname,
        )
    elif isinstance(
        obj, Compiled | AdaptiveCompiled | _MultiPhaseCompiled | SplitComplexCompiled
    ):
        target = obj.target
        source = getattr(obj, "_source", None) or getattr(obj, "_schedule", obj)
        is_generic = False
        plan = getattr(obj, "_plan", None) or getattr(obj, "_arg_plan", None)
        pos_names = (
            tuple(plan.names)
            if plan is not None
            else tuple(n for n, _ in obj._term.params)
        )
        display_name = obj._term.name
    else:
        raise TypeError(
            f"check_against_native expects a Schedule or Compiled object, "
            f"got {type(obj).__name__}"
        )

    if isinstance(obj, SplitComplexCompiled) or (
        isinstance(obj, Schedule)
        and not is_generic
        and getattr(obj, "_split_complex_meta", None) is not None
    ):
        pos_names = tuple(n for n, _ in source.term.params)
        meta = getattr(obj, "_split_complex_meta", None) or obj._meta
        whole = {part: n for n, pair in meta.split_map.items() for part in pair}

    runtime_args = dict(_bind_positional_args(pos_names, args, kwargs, display_name))
    const_vals: dict[str, Any] = {}
    spec_sched: Schedule | None = (
        obj if (isinstance(obj, Schedule) and not is_generic) else None
    )

    if is_generic:
        from loopty.ir.specialize import infer_type_bindings

        for cname, (spec, default) in source.unbound_const_params.items():
            if cname in runtime_args:
                const_vals[cname] = spec.check(runtime_args.pop(cname), cname)
            elif default is not pyinspect.Parameter.empty:
                const_vals[cname] = default
            else:
                raise TypeError(f"{source.qualname} requires Const argument {cname}")
        type_bindings = infer_type_bindings(
            source.unbound_type_params, source._param_dtypes, runtime_args
        )
        base_sched = (
            obj
            if isinstance(obj, Schedule)
            else (getattr(obj, "_schedule", None) or obj._plan.schedule)
        )
        spec_sched = base_sched.specialize(type_bindings, **const_vals)
        native_fn = _unwrap_native_callable(spec_sched)

    needs_queue = get_target_caps(target).requires_queue
    q = (
        (
            queue
            or getattr(obj, "queue", None)
            or _infer_queue_from_args(runtime_args)
            or process_queue()
        )
        if needs_queue
        else queue
    )
    comp_obj: Any = obj
    if isinstance(obj, Schedule):
        run_sched = spec_sched if spec_sched is not None else obj
        comp_obj = run_sched.compiled(q) if needs_queue else run_sched.compiled()
    offsets_dtypes = getattr(comp_obj, "offsets_dtypes", {})

    compiled_args = {
        k: _copy_for_compiled(
            v, target=target, queue=q, offsets_dtype=offsets_dtypes.get(k)
        )
        for k, v in runtime_args.items()
    }
    native_args = {k: _to_host_copy(v, queue=q) for k, v in runtime_args.items()}

    def _exec(runner: Any, extra: Mapping[str, Any]) -> Any:
        if needs_queue:
            res = runner(queue=q, **compiled_args, **extra)
            if runner.last_event is not None:
                runner.last_event.wait()
            else:
                q.finish()
            return res
        return runner(**compiled_args, **extra)

    if isinstance(obj, Schedule):
        got_raw = _exec(comp_obj, {})
        term, lowering = comp_obj._term, comp_obj._lowering
        sched_for_ex = spec_sched if spec_sched is not None else obj
    elif isinstance(obj, PolymorphicCompiled | _PolymorphicMultiPhaseCompiled):
        assert spec_sched is not None
        got_raw = _exec(obj, const_vals)
        term, lowering, sched_for_ex = spec_sched.term, spec_sched.lowering, spec_sched
    else:
        got_raw = _exec(obj, {})
        term, lowering = obj._term, obj._lowering
        sched_for_ex = getattr(obj, "_schedule", None) or getattr(obj, "_source", term)

    native_fn(**native_args)
    results = {
        (name := whole.get(out_name, out_name)): compare_arrays(
            name,
            _extract_host_output(got_raw[name], queue=q),
            _extract_host_output(native_args[name], queue=None),
            exactness=exactness_of_output(term, sched_for_ex, out_name),
            rtol=rtol,
            atol=atol,
        )
        for out_name in lowering.results
    }
    report = ParityReport(kernel_name=term.name, target=target, outputs=results)
    return report.raise_if_failed() if strict else report


# }}}


# {{{ Unified code, memory & occupancy inspector


@dataclass(frozen=True)
class InspectReport:
    """Unified static and device-occupancy inspection report."""

    kernel_name: str
    target: str
    code: str
    local_mem_bytes: int
    private_mem_bytes: int
    barrier_count: int
    barrier_locations: tuple[str, ...]
    pocl_opt_disabled: bool
    device_name: str | None = None
    max_work_group_size: int | None = None
    preferred_wg_multiple: int | None = None
    kernel_local_mem_size: int | None = None
    kernel_private_mem_size: int | None = None
    resplit_applied: bool = False
    cost_model: CostModelReport | None = None

    def __str__(self) -> str:
        lines = [f"InspectReport({self.kernel_name}, target={self.target})"]
        if self.device_name is not None:
            lines.append(f"  Device: {self.device_name}")
        lines.append(
            f"  Static memory: __local={self.local_mem_bytes} B, "
            f"__private={self.private_mem_bytes} B"
        )
        lines.append(f"  Barriers: {self.barrier_count}")
        if self.barrier_count:
            lines.extend(f"    - {loc}" for loc in self.barrier_locations)
        if (cm := self.cost_model) is not None:
            occ_s = (
                f"{cm.estimated_occupancy_pct:.1f}% ({cm.estimated_wgs_per_sm} WGs/SM)"
                if cm.estimated_occupancy_pct is not None
                else "n/a"
            )
            wg_s = str(cm.wg_size) if cm.wg_size is not None else "symbolic"
            lines.append(
                f"  Cost model ({cm.device.name}): wg={wg_s}, occ={occ_s}, "
                f"est_regs={cm.estimated_registers_per_item}/item, "
                f"score={cm.score:.1f}"
            )
            if (
                cm.coalesced_global_reads
                or cm.strided_global_reads
                or cm.coalesced_global_writes
                or cm.strided_global_writes
            ):
                lines.append(
                    f"  Global coalescing: reads={cm.coalesced_global_reads} "
                    f"coalesced / {cm.strided_global_reads} strided, "
                    f"writes={cm.coalesced_global_writes} coalesced / "
                    f"{cm.strided_global_writes} strided"
                )
            if cm.warnings:
                lines.extend(
                    [
                        f"  Perf warnings ({len(cm.warnings)}):",
                        *(
                            f"    - [{d.severity.upper()}] {d.code}: {d.summary}"
                            for d in cm.warnings
                        ),
                    ]
                )
        if self.device_name is not None or self.max_work_group_size is not None:
            lines.append(
                f"  Work-group info: max_wg={self.max_work_group_size}, "
                f"preferred_multiple={self.preferred_wg_multiple}, "
                f"kernel_local_mem={self.kernel_local_mem_size} B, "
                f"kernel_private_mem={self.kernel_private_mem_size} B"
            )
        if self.resplit_applied:
            lines.append(
                "  NOTE: Automatic work-group resplit was applied to fit "
                "device CL_KERNEL_WORK_GROUP_SIZE."
            )
        if self.pocl_opt_disabled:
            lines.append(
                "  WARNING: PoCL -cl-opt-disable workaround is ACTIVE on this kernel! "
                "LLVM CPU optimizations are disabled to avoid a PoCL 7.x "
                "miscompilation; expect reduced CPU performance on PoCL."
            )
        lines.extend(["", "--- Generated Code ---", self.code.rstrip()])
        return "\n".join(lines)


_BARRIER_RE = re.compile(r"\bbarrier\s*\(")


def _find_barriers_in_code(code: str) -> tuple[str, ...]:
    return tuple(
        f"line {lineno}: {stripped}"
        for lineno, raw in enumerate(code.splitlines(), start=1)
        if (stripped := raw.split("//", 1)[0].strip()) and _BARRIER_RE.search(stripped)
    )


def _static_temp_memory(t_unit: Any) -> tuple[int, int]:
    import loopy as lp

    from loopty.perf.cost_model import (
        _dtype_itemsize,
        _eval_shape_elems,
        _iter_subkernels,
    )

    local_b = private_b = 0
    for sub in _iter_subkernels(t_unit):
        for tv in getattr(sub, "temporary_variables", {}).values():
            shape = getattr(tv, "shape", ())
            if isinstance(shape, tuple) and not all(
                isinstance(d, int | np.integer) for d in shape
            ):
                continue
            n_el = _eval_shape_elems(shape, {}, lp.auto)
            itemsize = _dtype_itemsize(getattr(tv, "dtype", None))
            if n_el is None or itemsize is None:
                continue
            addr = getattr(tv, "address_space", None)
            if addr == lp.AddressSpace.LOCAL:
                local_b += n_el * itemsize
            elif addr == lp.AddressSpace.PRIVATE:
                private_b += n_el * itemsize
    return local_b, private_b


def _query_opencl_kernel_metrics(
    build_info: Any, device: Any
) -> tuple[int | None, int | None, int | None, int | None]:
    if device is None or build_info is None or not hasattr(build_info, "cl_kernels"):
        return None, None, None, None
    import pyopencl as cl

    buckets: dict[str, list[int]] = {
        "WORK_GROUP_SIZE": [],
        "PREFERRED_WORK_GROUP_SIZE_MULTIPLE": [],
        "LOCAL_MEM_SIZE": [],
        "PRIVATE_MEM_SIZE": [],
    }
    for obj in vars(build_info.cl_kernels).values():
        if not isinstance(obj, cl.Kernel):
            continue
        for attr, bucket in buckets.items():
            try:
                bucket.append(
                    int(
                        obj.get_work_group_info(
                            getattr(cl.kernel_work_group_info, attr), device
                        )
                    )
                )
            except Exception:  # noqa: BLE001
                continue
    return (
        min(buckets["WORK_GROUP_SIZE"]) if buckets["WORK_GROUP_SIZE"] else None,
        max(buckets["PREFERRED_WORK_GROUP_SIZE_MULTIPLE"])
        if buckets["PREFERRED_WORK_GROUP_SIZE_MULTIPLE"]
        else None,
        max(buckets["LOCAL_MEM_SIZE"]) if buckets["LOCAL_MEM_SIZE"] else None,
        max(buckets["PRIVATE_MEM_SIZE"]) if buckets["PRIVATE_MEM_SIZE"] else None,
    )


def _has_cl_opt_disable(t_unit: Any) -> bool:
    try:
        return "-cl-opt-disable" in (
            t_unit.default_entrypoint.options.build_options or ()
        )
    except Exception:  # noqa: BLE001
        return False


def _inspect_tunit(
    t_unit: Any,
    *,
    kernel_name: str,
    target: str,
    device: Any = None,
    build_info: Any = None,
    resplit_applied: bool = False,
) -> InspectReport:
    import loopy as lp

    from loopty.perf.cost_model import analyze_tunit
    from loopty.verify.isl_reading import declining

    with declining():
        code = lp.generate_code_v2(t_unit).device_code()
    local_b, private_b = _static_temp_memory(t_unit)
    barriers = _find_barriers_in_code(code)
    if not barriers and not get_target_caps(target).requires_queue:
        barriers = tuple(
            f"ir:{insn.id} ({getattr(insn, 'synchronization_kind', 'local')})"
            for insn in t_unit.default_entrypoint.instructions
            if isinstance(insn, lp.BarrierInstruction)
        )
    max_wg, pref_mult, k_local, k_priv = _query_opencl_kernel_metrics(
        build_info, device
    )
    if (
        device is not None
        and max_wg is None
        and isinstance(raw := getattr(device, "max_work_group_size", None), int)
    ):
        max_wg = raw
    try:
        cost_model: CostModelReport | None = analyze_tunit(
            t_unit,
            kernel_name=kernel_name,
            target=target,
            device=device,
            barrier_count_override=len(barriers),
        )
    except Exception:  # noqa: BLE001
        cost_model = None

    return InspectReport(
        kernel_name=kernel_name,
        target=target,
        code=code,
        local_mem_bytes=local_b,
        private_mem_bytes=private_b,
        barrier_count=len(barriers),
        barrier_locations=barriers,
        pocl_opt_disabled=_has_cl_opt_disable(t_unit),
        device_name=device.name.strip()
        if (device is not None and hasattr(device, "name"))
        else None,
        max_work_group_size=max_wg,
        preferred_wg_multiple=pref_mult,
        kernel_local_mem_size=k_local,
        kernel_private_mem_size=k_priv,
        resplit_applied=resplit_applied,
        cost_model=cost_model,
    )


def inspect_schedule(obj: Any, queue: Any = None) -> Any:
    """Inspect generated code, static local/private memory, barriers, and occupancy.

    For a kernel that ``compile_c()`` built, read the machine code of its innermost
    loops instead (:func:`loopty.perf.machine_code.read_machine_code`).
    """
    if _is_native_c(obj):
        from loopty.perf.machine_code import read_machine_code

        return read_machine_code(obj)
    from loopty.backends.compiled import (
        AdaptiveCompiled,
        Compiled,
        PolymorphicCompiled,
        _choose_wg_tile,
    )
    from loopty.perf.cost_model import _aggregate_phase_reports
    from loopty.pipeline.launches import (
        _MultiPhaseCompiled,
        _PolymorphicMultiPhaseCompiled,
    )
    from loopty.schedule import Schedule

    if isinstance(obj, PolymorphicCompiled | _PolymorphicMultiPhaseCompiled):
        if (rep := obj._representative_compiled()) is None:
            raise TypeError(
                f"Cannot inspect an unspecialized {type(obj).__name__} "
                "with no default DType/Const bindings "
                "and no cached calls; call compiled.specialize(...) first."
            )
        return inspect_schedule(rep, queue=queue)
    if isinstance(obj, Compiled):
        return _inspect_tunit(
            obj._kernel,
            kernel_name=obj._term.name,
            target=obj._target,
            device=obj._device,
            build_info=obj._build_info,
            resplit_applied=obj._resplit_applied,
        )
    if isinstance(obj, AdaptiveCompiled):
        tile = _choose_wg_tile(
            obj._device,
            None,
            None,
            prefer_inner=obj._prefer_inner,
            target_wg=obj._target_wg,
        )
        return inspect_schedule(obj._get_variant(tile))
    if isinstance(obj, _MultiPhaseCompiled):
        reps = [inspect_schedule(p) for p in obj._phases]
        cms = [r.cost_model for r in reps if r.cost_model is not None]

        def _opt(attr: str, fn: Any) -> Any:
            vals = [v for r in reps if (v := getattr(r, attr)) is not None]
            return fn(vals) if vals else None

        return InspectReport(
            kernel_name=obj._term.name,
            target=obj._target,
            code="\n\n".join(
                f"// === Phase {i + 1}/{len(reps)}: {r.kernel_name} ===\n{r.code}"
                for i, r in enumerate(reps)
            ),
            local_mem_bytes=sum(r.local_mem_bytes for r in reps),
            private_mem_bytes=sum(r.private_mem_bytes for r in reps),
            barrier_count=sum(r.barrier_count for r in reps),
            barrier_locations=tuple(
                f"[phase {i + 1}] {loc}"
                for i, r in enumerate(reps)
                for loc in r.barrier_locations
            ),
            pocl_opt_disabled=any(r.pocl_opt_disabled for r in reps),
            device_name=reps[0].device_name if reps else None,
            max_work_group_size=_opt("max_work_group_size", min),
            preferred_wg_multiple=_opt("preferred_wg_multiple", max),
            kernel_local_mem_size=_opt("kernel_local_mem_size", max),
            kernel_private_mem_size=_opt("kernel_private_mem_size", max),
            resplit_applied=any(r.resplit_applied for r in reps),
            cost_model=_aggregate_phase_reports(
                obj._term.name, obj._target, cms[0].device, cms
            )
            if cms
            else None,
        )
    if isinstance(obj, Schedule):
        if getattr(obj.source, "is_generic", False):
            raise TypeError(
                "Cannot inspect a generic Schedule with unbound DType/Const "
                "parameters; call schedule.specialize(...) first."
            )
        if queue is not None and get_target_caps(obj.target).requires_queue:
            return inspect_schedule(obj.compiled(queue))
        obj.require_buildable()
        return _inspect_tunit(obj.kernel, kernel_name=obj.term.name, target=obj.target)
    raise TypeError(
        f"inspect_schedule expects a Schedule or Compiled object, "
        f"got {type(obj).__name__}"
    )


def _is_native_c(obj: Any) -> bool:
    from loopty.backends.native_c import NativeCKernel

    while not isinstance(obj, NativeCKernel) and "_inner" in getattr(
        obj, "__dict__", {}
    ):
        obj = obj._inner
    return isinstance(obj, NativeCKernel)


inspect = inspect_schedule


# }}}
