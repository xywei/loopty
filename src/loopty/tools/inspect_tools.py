"""Numerical parity verification and unified code/memory/occupancy inspection.

Provides:
- :func:`check_against_native` / :class:`ParityReport` / :class:`OutputParity`
- :func:`inspect` (:func:`inspect_schedule`) / :class:`InspectReport`
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from loopty.cost_model import CostModelReport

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
                f"  {self.name}: {status} (shape mismatch: "
                f"got {self.shape_got}, want {self.shape_want})"
            )
        flags: list[str] = []
        if self.got_nans or self.want_nans:
            flags.append(f"NaNs got={self.got_nans}/want={self.want_nans}")
        if self.got_infs or self.want_infs:
            flags.append(f"Infs got={self.got_infs}/want={self.want_infs}")
        flag_str = f" [{', '.join(flags)}]" if flags else ""
        idx_str = (
            f" at {self.worst_index} "
            f"(got={self.got_at_worst!r}, want={self.want_at_worst!r})"
            if self.worst_index
            else ""
        )
        ex_str = f" ({self.exactness})" if self.exactness else ""
        return (
            f"  {self.name}: {status}{ex_str} "
            f"max_abs={self.max_abs_err:.3e}, max_rel={self.max_rel_err:.3e}"
            f"{idx_str}{flag_str}"
        )


@dataclass(frozen=True)
class ParityReport:
    """Numerical parity report comparing compiled execution against native Python."""

    kernel_name: str
    target: str
    outputs: dict[str, OutputParity]

    @property
    def ok(self) -> bool:
        """True if every output passed parity verification."""
        return all(out.ok for out in self.outputs.values())

    def __bool__(self) -> bool:
        return self.ok

    def raise_if_failed(self) -> ParityReport:
        """Raise :class:`AssertionError` with formatted report if any output failed."""
        if not self.ok:
            raise AssertionError(str(self))
        return self

    def __str__(self) -> str:
        verdict = "PASS" if self.ok else "FAIL"
        header = f"ParityReport({self.kernel_name}, target={self.target}): {verdict}"
        if not self.outputs:
            return f"{header}\n  (no outputs)"
        lines = [header, *(str(out) for out in self.outputs.values())]
        return "\n".join(lines)


def _count_nonfinite(arr: np.ndarray) -> tuple[int, int]:
    """Return ``(nan_count, inf_count)`` for ``arr`` (0, 0 for non-float/complex)."""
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
    from loopty.tolerance import TOLERANCE, TOLERANCE_FLOOR, disagreement

    got_arr = np.asarray(got)
    want_arr = np.asarray(want)
    got_nans, got_infs = _count_nonfinite(got_arr)
    want_nans, want_infs = _count_nonfinite(want_arr)

    if got_arr.shape != want_arr.shape:
        return OutputParity(
            name=name,
            ok=False,
            max_abs_err=float("inf"),
            max_rel_err=float("inf"),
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

    if want_arr.size == 0:
        return OutputParity(
            name=name,
            ok=True,
            max_abs_err=0.0,
            max_rel_err=0.0,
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
    g = got_arr.astype(common, copy=False)
    w = want_arr.astype(common, copy=False)
    flat_g = g.reshape(-1)
    flat_w = w.reshape(-1)

    use_custom_tol = rtol is not None or atol is not None
    eff_exactness = exactness or "approx"

    if not use_custom_tol:
        differs = np.asarray(disagreement(g, w, eff_exactness)).reshape(-1)
        eps = TOLERANCE.get(eff_exactness, 1e-6)
        rtol_eff = eps
        atol_eff = eps * TOLERANCE_FLOOR
    else:
        rtol_eff = 0.0 if rtol is None else float(rtol)
        atol_eff = 0.0 if atol is None else float(atol)
        if common.kind not in "fc":
            differs = np.asarray(flat_g != flat_w, dtype=bool)
        else:
            parts = [
                np.stack([side.real, side.imag], axis=-1)
                if side.dtype.kind == "c"
                else side[..., np.newaxis]
                for side in (flat_g, flat_w)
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
        np.isfinite(flat_g) & np.isfinite(flat_w)
        if common.kind in "fc"
        else np.ones(flat_g.shape, dtype=bool)
    )

    with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
        if common.kind in "fc":
            abs_diff = np.abs(flat_g - flat_w)
        else:
            abs_diff = np.abs(
                flat_g.astype(np.float64) - flat_w.astype(np.float64)
            )
        want_mag = np.abs(flat_w).astype(np.float64)
        allowed = atol_eff + rtol_eff * want_mag
        rel_diff = np.where(
            abs_diff == 0.0,
            0.0,
            np.where(want_mag > 0.0, abs_diff / want_mag, np.inf),
        )

    unmatched_nonfinite = np.flatnonzero(differs & ~finite)
    if unmatched_nonfinite.size > 0:
        flat_idx = int(unmatched_nonfinite[0])
        max_abs = float("inf")
        max_rel = float("inf")
    elif finite.any():
        fin_indices = np.flatnonzero(finite)
        fin_abs = abs_diff[finite]
        fin_rel = rel_diff[finite]
        fin_allowed = allowed[finite]
        max_abs = float(np.max(fin_abs))
        max_rel = float(np.max(fin_rel))

        if not use_custom_tol and eff_exactness == "exact":
            if max_abs > 0.0:
                k = int(np.argmax(fin_abs))
                flat_idx = int(fin_indices[k])
            elif differs.any():
                # Bitwise difference (e.g. -0.0 vs +0.0)
                flat_idx = int(np.flatnonzero(differs)[0])
            else:
                flat_idx = int(fin_indices[0])
        else:
            ratio = np.divide(
                fin_abs,
                fin_allowed,
                out=np.where(fin_abs > 0, np.inf, 0.0).astype(float),
                where=fin_allowed > 0,
            )
            max_ratio = ratio.max()
            tied = np.flatnonzero(ratio == max_ratio)
            # Break ties by largest absolute error, then smallest index
            best_in_tied = int(np.argmax(fin_abs[tied]))
            k = int(tied[best_in_tied])
            flat_idx = int(fin_indices[k])
    else:
        # All cells are matching non-finite (e.g. matching NaNs or matching Infs)
        flat_idx = 0
        max_abs = 0.0
        max_rel = 0.0

    worst_index = tuple(int(i) for i in np.unravel_index(flat_idx, got_arr.shape))
    got_val = got_arr.reshape(-1)[flat_idx].item()
    want_val = want_arr.reshape(-1)[flat_idx].item()

    return OutputParity(
        name=name,
        ok=ok,
        max_abs_err=max_abs,
        max_rel_err=max_rel,
        worst_index=worst_index,
        got_at_worst=got_val,
        want_at_worst=want_val,
        got_nans=got_nans,
        got_infs=got_infs,
        want_nans=want_nans,
        want_infs=want_infs,
        exactness="" if use_custom_tol else eff_exactness,
        shape_got=tuple(got_arr.shape),
        shape_want=tuple(want_arr.shape),
    )


def _unwrap_native_callable(obj: Any) -> Any:
    """Find the underlying callable Kernel or Program for ``obj``."""
    cur = obj
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        from loopty.kernel import Kernel, Program

        if isinstance(cur, (Kernel, Program)):
            return cur
        nxt = getattr(cur, "_schedule", None)
        if nxt is not None and nxt is not cur:
            cur = nxt
            continue
        nxt = getattr(cur, "source", None)
        if nxt is None:
            nxt = getattr(cur, "_source", None)
        if nxt is None:
            break
        cur = nxt
    raise TypeError(
        f"Cannot locate a native Python kernel/program callable for {obj!r}. "
        "check_against_native requires a Schedule or Compiled built from a "
        "@kernel or @program."
    )


def _infer_queue_from_args(args_map: Mapping[str, Any]) -> Any:
    """Return the first PyOpenCL queue attached to any device array argument."""
    from loopty.compiled import Rows, on_a_device

    for val in args_map.values():
        arr = val.values if isinstance(val, Rows) else val
        if on_a_device(arr):
            q = getattr(arr, "queue", None)
            if q is not None:
                return q
    return None


def _to_host_copy(value: Any, queue: Any = None) -> Any:
    """Convert any host or device argument into a fresh host copy for native Python."""
    from loopty.arr import Arr
    from loopty.compiled import Rows, on_a_device
    from loopty.executor import _copy

    if isinstance(value, Rows):
        vals = (
            value.values.get(queue=queue)
            if on_a_device(value.values)
            else np.array(value.values, copy=True)
        )
        offs = (
            value.offsets.get(queue=queue)
            if on_a_device(value.offsets)
            else np.array(value.offsets, copy=True)
        )
        return Arr(vals.copy(), offs.copy())
    if on_a_device(value):
        return value.get(queue=queue).copy()
    if isinstance(value, Arr):
        return _copy(value)
    if isinstance(value, np.ndarray):
        return value.copy()
    return _copy(value)


def _copy_for_compiled(
    value: Any,
    *,
    target: str,
    queue: Any = None,
    offsets_dtype: np.dtype | None = None,
) -> Any:
    """Return a fresh copy of ``value`` for compiled execution (non-mutating)."""
    from loopty.arr import Arr
    from loopty.compiled import Rows, on_a_device
    from loopty.executor import _copy

    if target == "opencl":
        import pyopencl.array as cla

        def _copy_dev(arr: Any) -> Any:
            if on_a_device(arr):
                return cla.to_device(queue, arr.get(queue=queue).copy())
            return cla.to_device(queue, np.array(arr, copy=True))

        if isinstance(value, Rows):
            return Rows(_copy_dev(value.values), offsets=_copy_dev(value.offsets))
        if isinstance(value, Arr):
            if value.is_ragged:
                offs = value.offsets
                if offsets_dtype is not None and np.dtype(offs.dtype) != offsets_dtype:
                    offs = np.asarray(offs, dtype=offsets_dtype)
                return Rows(_copy_dev(value.numpy()), offsets=_copy_dev(offs))
            return _copy_dev(value.numpy())
        if on_a_device(value) or isinstance(value, np.ndarray):
            return _copy_dev(value)
        return value

    # C / host target
    if isinstance(value, Rows):
        vals = (
            value.values.get(queue=queue)
            if on_a_device(value.values)
            else np.array(value.values, copy=True)
        )
        offs = (
            value.offsets.get(queue=queue)
            if on_a_device(value.offsets)
            else np.array(value.offsets, copy=True)
        )
        if offsets_dtype is not None and np.dtype(offs.dtype) != offsets_dtype:
            offs = np.asarray(offs, dtype=offsets_dtype)
        return Rows(vals.copy(), offsets=offs.copy())
    if on_a_device(value):
        return value.get(queue=queue).copy()
    if isinstance(value, Arr):
        if (
            value.is_ragged
            and offsets_dtype is not None
            and np.dtype(value.offsets.dtype) != offsets_dtype
        ):
            return Rows(
                np.array(value.numpy(), copy=True),
                offsets=np.asarray(value.offsets, dtype=offsets_dtype),
            )
        return _copy(value)
    if isinstance(value, np.ndarray):
        return value.copy()
    return _copy(value)


def _extract_host_output(value: Any, queue: Any = None) -> np.ndarray:
    """Read an output value (device or host) as a host NumPy array."""
    from loopty.arr import Arr
    from loopty.compiled import Rows, on_a_device

    if isinstance(value, Rows):
        return (
            value.values.get(queue=queue)
            if on_a_device(value.values)
            else np.asarray(value.values)
        )
    if on_a_device(value):
        return value.get(queue=queue)
    if isinstance(value, Arr):
        if value.domain is not None:
            return np.asarray(value.cells())
        return np.asarray(value.numpy())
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
    """Run ``obj`` (Schedule or Compiled) and its native Python reference on copies.

    Works uniformly for both C (NumPy / :class:`~loopty.arr.Arr`) and OpenCL
    (``pyopencl.array.Array`` / :class:`~loopty.compiled.Rows`) without mutating
    caller inputs.
    """
    import inspect as pyinspect

    from loopty.compiled import (
        AdaptiveCompiled,
        Compiled,
        PolymorphicCompiled,
        _bind_positional_args,
        _positional_names,
    )
    from loopty.executor import exactness_of_output, process_queue
    from loopty.launches import _MultiPhaseCompiled, _PolymorphicMultiPhaseCompiled
    from loopty.schedule import Schedule

    native_fn = _unwrap_native_callable(obj)

    # Determine target, parameter order, and const parameters
    if isinstance(obj, Schedule):
        target = obj.target
        source = obj.source
        is_generic = getattr(source, "is_generic", False)
        pos_names = (
            _positional_names(source)
            if is_generic
            else tuple(name for name, _ in obj.term.params)
        )
        display_name = (
            source.qualname if is_generic else obj.term.name
        )
    elif isinstance(obj, (PolymorphicCompiled, _PolymorphicMultiPhaseCompiled)):
        target = obj.target
        source = obj._source
        is_generic = True
        pos_names = obj._pos_names
        display_name = source.qualname
    elif isinstance(obj, (Compiled, AdaptiveCompiled, _MultiPhaseCompiled)):
        target = obj.target
        source = getattr(obj, "_source", None) or getattr(obj, "_schedule", obj)
        is_generic = False
        plan = getattr(obj, "_plan", None) or getattr(obj, "_arg_plan", None)
        pos_names = tuple(plan.names) if plan is not None else tuple(
            name for name, _ in obj._term.params
        )
        display_name = obj._term.name
    else:
        raise TypeError(
            f"check_against_native expects a Schedule or Compiled object, "
            f"got {type(obj).__name__}"
        )

    bound = _bind_positional_args(pos_names, args, kwargs, display_name)

    # Separate unbound Const params if generic
    const_vals: dict[str, Any] = {}
    runtime_args = dict(bound)
    spec_sched: Schedule | None = (
        obj if isinstance(obj, Schedule) and not is_generic else None
    )

    if is_generic:
        from loopty.specialize import infer_type_bindings

        unbound_consts = source.unbound_const_params
        unbound_types = source.unbound_type_params
        for cname, (spec, default) in unbound_consts.items():
            if cname in runtime_args:
                const_vals[cname] = spec.check(runtime_args.pop(cname), cname)
            elif default is not pyinspect.Parameter.empty:
                const_vals[cname] = default
            else:
                raise TypeError(
                    f"{source.qualname} requires Const argument {cname}"
                )
        type_bindings = infer_type_bindings(
            unbound_types, source._param_dtypes, runtime_args
        )
        base_sched = (
            obj
            if isinstance(obj, Schedule)
            else getattr(obj, "_schedule", None) or obj._plan.schedule
        )
        spec_sched = base_sched.specialize(type_bindings, **const_vals)
        native_fn = _unwrap_native_callable(spec_sched)

    # Resolve queue for OpenCL target
    q = queue
    if target == "opencl":
        if q is None:
            q = getattr(obj, "queue", None)
        if q is None:
            q = _infer_queue_from_args(runtime_args)
        if q is None:
            q = process_queue()

    # Compile upfront when given a Schedule so we know exact offsets_dtypes
    comp_obj: Any = obj
    if isinstance(obj, Schedule):
        run_sched = spec_sched if spec_sched is not None else obj
        comp_obj = run_sched.compiled(q) if target == "opencl" else run_sched.compiled()
    offsets_dtypes = getattr(comp_obj, "offsets_dtypes", {})

    # Prepare isolated copies for compiled and native runs
    compiled_args = {
        k: _copy_for_compiled(
            v, target=target, queue=q, offsets_dtype=offsets_dtypes.get(k)
        )
        for k, v in runtime_args.items()
    }
    native_args = {
        k: _to_host_copy(v, queue=q)
        for k, v in runtime_args.items()
    }

    # Execute compiled schedule/object
    if isinstance(obj, Schedule):
        run_sched = spec_sched if spec_sched is not None else obj
        comp = comp_obj
        if target == "opencl":
            got_raw = comp(queue=q, **compiled_args)
            if comp.last_event is not None:
                comp.last_event.wait()
            else:
                q.finish()
        else:
            got_raw = comp(**compiled_args)
        term = comp._term
        lowering = comp._lowering
        sched_for_exactness = run_sched
    elif isinstance(obj, (PolymorphicCompiled, _PolymorphicMultiPhaseCompiled)):
        assert spec_sched is not None
        if target == "opencl":
            got_raw = obj(queue=q, **compiled_args, **const_vals)
            if obj.last_event is not None:
                obj.last_event.wait()
            else:
                q.finish()
        else:
            got_raw = obj(**compiled_args, **const_vals)
        term = spec_sched.term
        lowering = spec_sched.lowering
        sched_for_exactness = spec_sched
    else:
        if target == "opencl":
            got_raw = obj(queue=q, **compiled_args)
            if obj.last_event is not None:
                obj.last_event.wait()
            else:
                q.finish()
        else:
            got_raw = obj(**compiled_args)
        term = obj._term
        lowering = obj._lowering
        sched_for_exactness = getattr(obj, "_schedule", None) or getattr(
            obj, "_source", term
        )

    # Execute native Python reference on host copies
    native_fn(**native_args)

    # Compare every output
    results: dict[str, OutputParity] = {}
    for out_name in lowering.results:
        got_host = _extract_host_output(got_raw[out_name], queue=q)
        want_host = _extract_host_output(native_args[out_name], queue=None)
        ex = exactness_of_output(term, sched_for_exactness, out_name)
        results[out_name] = compare_arrays(
            out_name,
            got_host,
            want_host,
            exactness=ex,
            rtol=rtol,
            atol=atol,
        )

    report = ParityReport(
        kernel_name=term.name,
        target=target,
        outputs=results,
    )
    if strict:
        report.raise_if_failed()
    return report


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
        lines = [
            f"InspectReport({self.kernel_name}, target={self.target})",
        ]
        if self.device_name is not None:
            lines.append(f"  Device: {self.device_name}")
        lines.append(
            f"  Static memory: __local={self.local_mem_bytes} B, "
            f"__private={self.private_mem_bytes} B"
        )
        if self.barrier_count:
            lines.append(f"  Barriers: {self.barrier_count}")
            for loc in self.barrier_locations:
                lines.append(f"    - {loc}")
        else:
            lines.append("  Barriers: 0")
        if self.cost_model is not None:
            cm = self.cost_model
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
                    f"  Global coalescing: reads={cm.coalesced_global_reads} coalesced "
                    f"/ {cm.strided_global_reads} strided, "
                    f"writes={cm.coalesced_global_writes} coalesced "
                    f"/ {cm.strided_global_writes} strided"
                )
            if cm.warnings:
                lines.append(f"  Perf warnings ({len(cm.warnings)}):")
                for diag in cm.warnings:
                    lines.append(
                        f"    - [{diag.severity.upper()}] {diag.code}: {diag.summary}"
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
        lines.append("")
        lines.append("--- Generated Code ---")
        lines.append(self.code.rstrip())
        return "\n".join(lines)


_BARRIER_RE = re.compile(r"\bbarrier\s*\(")


def _find_barriers_in_code(code: str) -> tuple[str, ...]:
    """Find all emitted OpenCL ``barrier(...)`` calls with 1-based line numbers."""
    found: list[str] = []
    for lineno, raw_line in enumerate(code.splitlines(), start=1):
        # Strip // line comments before matching
        stripped = raw_line.split("//", 1)[0].strip()
        if not stripped:
            continue
        if _BARRIER_RE.search(stripped):
            found.append(f"line {lineno}: {stripped}")
    return tuple(found)


def _static_temp_memory(t_unit: Any) -> tuple[int, int]:
    """Return ``(local_mem_bytes, private_mem_bytes)`` across all callables."""
    import loopy as lp

    local_bytes = 0
    private_bytes = 0
    seen_kernels: set[int] = set()
    callables = list(getattr(t_unit, "callables_table", {}).values())
    if not callables:
        entry = getattr(t_unit, "default_entrypoint", None)
        if entry is not None:
            callables = [entry]

    for item in callables:
        sub = getattr(item, "subkernel", item)
        if not hasattr(sub, "temporary_variables") or id(sub) in seen_kernels:
            continue
        seen_kernels.add(id(sub))
        for tv in sub.temporary_variables.values():
            shape = getattr(tv, "shape", ())
            if shape is None or shape == () or shape is lp.auto:
                n_elems = 1
            elif isinstance(shape, tuple):
                if not all(isinstance(d, int | np.integer) for d in shape):
                    continue
                n_elems = math.prod(int(d) for d in shape) if shape else 1
            else:
                continue

            dtype_obj = getattr(tv, "dtype", None)
            np_dt = getattr(dtype_obj, "numpy_dtype", dtype_obj)
            try:
                itemsize = int(np.dtype(np_dt).itemsize)
            except Exception:  # noqa: BLE001
                continue

            nbytes = n_elems * itemsize
            addr = getattr(tv, "address_space", None)
            if addr == lp.AddressSpace.LOCAL:
                local_bytes += nbytes
            elif addr == lp.AddressSpace.PRIVATE:
                private_bytes += nbytes
    return local_bytes, private_bytes


def _query_opencl_kernel_metrics(
    build_info: Any, device: Any
) -> tuple[int | None, int | None, int | None, int | None]:
    """Query ``(max_wg, pref_mult, local_mem, private_mem)`` from OpenCL kernels."""
    if device is None or build_info is None or not hasattr(build_info, "cl_kernels"):
        return None, None, None, None
    import pyopencl as cl

    max_wgs: list[int] = []
    pref_mults: list[int] = []
    local_mems: list[int] = []
    priv_mems: list[int] = []

    for obj in vars(build_info.cl_kernels).values():
        if not isinstance(obj, cl.Kernel):
            continue
        for attr, bucket in (
            ("WORK_GROUP_SIZE", max_wgs),
            ("PREFERRED_WORK_GROUP_SIZE_MULTIPLE", pref_mults),
            ("LOCAL_MEM_SIZE", local_mems),
            ("PRIVATE_MEM_SIZE", priv_mems),
        ):
            try:
                val = int(
                    obj.get_work_group_info(
                        getattr(cl.kernel_work_group_info, attr), device
                    )
                )
                bucket.append(val)
            except Exception:  # noqa: BLE001
                continue

    return (
        min(max_wgs) if max_wgs else None,
        max(pref_mults) if pref_mults else None,
        max(local_mems) if local_mems else None,
        max(priv_mems) if priv_mems else None,
    )


def _has_cl_opt_disable(t_unit: Any) -> bool:
    """Return True if ``-cl-opt-disable`` is present in ``t_unit`` build options."""
    try:
        opts = t_unit.default_entrypoint.options.build_options or ()
        return "-cl-opt-disable" in opts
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
    """Build an :class:`InspectReport` from a loopy TranslationUnit."""
    import loopy as lp

    from loopty.isl_reading import declining

    with declining():
        code = lp.generate_code_v2(t_unit).device_code()
    local_bytes, private_bytes = _static_temp_memory(t_unit)
    barriers = _find_barriers_in_code(code)
    if not barriers and target != "opencl":
        # Check for BarrierInstruction in IR on non-OpenCL targets
        entry = t_unit.default_entrypoint
        ir_barriers = [
            f"ir:{insn.id} ({getattr(insn, 'synchronization_kind', 'local')})"
            for insn in entry.instructions
            if isinstance(insn, lp.BarrierInstruction)
        ]
        barriers = tuple(ir_barriers)

    pocl_opt_disabled = _has_cl_opt_disable(t_unit)
    device_name = (
        device.name.strip()
        if device is not None and hasattr(device, "name")
        else None
    )
    max_wg, pref_mult, k_local, k_priv = _query_opencl_kernel_metrics(
        build_info, device
    )
    if device is not None and max_wg is None:
        raw_max_wg = getattr(device, "max_work_group_size", None)
        if isinstance(raw_max_wg, int):
            max_wg = raw_max_wg

    cost_model: CostModelReport | None
    try:
        from loopty.cost_model import analyze_tunit

        cost_model = analyze_tunit(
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
        local_mem_bytes=local_bytes,
        private_mem_bytes=private_bytes,
        barrier_count=len(barriers),
        barrier_locations=barriers,
        pocl_opt_disabled=pocl_opt_disabled,
        device_name=device_name,
        max_work_group_size=max_wg,
        preferred_wg_multiple=pref_mult,
        kernel_local_mem_size=k_local,
        kernel_private_mem_size=k_priv,
        resplit_applied=resplit_applied,
        cost_model=cost_model,
    )


def inspect_schedule(obj: Any, queue: Any = None) -> InspectReport:
    """Inspect generated code, static local/private memory, barriers, and occupancy.

    Accepts a :class:`~loopty.schedule.Schedule`, :class:`~loopty.compiled.Compiled`,
    :class:`~loopty.compiled.AdaptiveCompiled`, or multi-phase compiled runner.
    """
    from loopty.compiled import (
        AdaptiveCompiled,
        Compiled,
        PolymorphicCompiled,
        _choose_wg_tile,
    )
    from loopty.launches import _MultiPhaseCompiled, _PolymorphicMultiPhaseCompiled
    from loopty.schedule import Schedule

    if isinstance(obj, (PolymorphicCompiled, _PolymorphicMultiPhaseCompiled)):
        rep = obj._representative_compiled()
        if rep is None:
            raise TypeError(
                f"Cannot inspect an unspecialized {type(obj).__name__} with no "
                "default DType/Const bindings and no cached calls; call "
                "compiled.specialize(...) first."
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
        variant = obj._get_variant(tile)
        return inspect_schedule(variant)

    if isinstance(obj, _MultiPhaseCompiled):
        phase_reports = [inspect_schedule(p) for p in obj._phases]
        combined_code = "\n\n".join(
            f"// === Phase {i + 1}/{len(phase_reports)}: {r.kernel_name} ===\n{r.code}"
            for i, r in enumerate(phase_reports)
        )
        all_barriers = tuple(
            f"[phase {i + 1}] {loc}"
            for i, r in enumerate(phase_reports)
            for loc in r.barrier_locations
        )
        max_wgs = [
            r.max_work_group_size
            for r in phase_reports
            if r.max_work_group_size is not None
        ]
        prefs = [
            r.preferred_wg_multiple
            for r in phase_reports
            if r.preferred_wg_multiple is not None
        ]
        klocs = [
            r.kernel_local_mem_size
            for r in phase_reports
            if r.kernel_local_mem_size is not None
        ]
        kprivs = [
            r.kernel_private_mem_size
            for r in phase_reports
            if r.kernel_private_mem_size is not None
        ]
        phase_cms = [
            r.cost_model for r in phase_reports if r.cost_model is not None
        ]
        agg_cm: CostModelReport | None = None
        if phase_cms:
            from loopty.cost_model import _aggregate_phase_reports

            agg_cm = _aggregate_phase_reports(
                obj._term.name,
                obj._target,
                phase_cms[0].device,
                phase_cms,
            )
        return InspectReport(
            kernel_name=obj._term.name,
            target=obj._target,
            code=combined_code,
            local_mem_bytes=sum(r.local_mem_bytes for r in phase_reports),
            private_mem_bytes=sum(r.private_mem_bytes for r in phase_reports),
            barrier_count=sum(r.barrier_count for r in phase_reports),
            barrier_locations=all_barriers,
            pocl_opt_disabled=any(r.pocl_opt_disabled for r in phase_reports),
            device_name=phase_reports[0].device_name if phase_reports else None,
            max_work_group_size=min(max_wgs) if max_wgs else None,
            preferred_wg_multiple=max(prefs) if prefs else None,
            kernel_local_mem_size=max(klocs) if klocs else None,
            kernel_private_mem_size=max(kprivs) if kprivs else None,
            resplit_applied=any(r.resplit_applied for r in phase_reports),
            cost_model=agg_cm,
        )

    if isinstance(obj, Schedule):
        if getattr(obj.source, "is_generic", False):
            raise TypeError(
                "Cannot inspect a generic Schedule with unbound DType/Const "
                "parameters; call schedule.specialize(...) first."
            )
        if queue is not None and obj.target == "opencl":
            compiled = obj.compiled(queue)
            return inspect_schedule(compiled)
        obj.require_buildable()
        return _inspect_tunit(
            obj.kernel,
            kernel_name=obj.term.name,
            target=obj.target,
        )

    raise TypeError(
        f"inspect_schedule expects a Schedule or Compiled object, "
        f"got {type(obj).__name__}"
    )


#: Alias for :func:`inspect_schedule`, exported as :func:`loopty.tools.inspect`.
inspect = inspect_schedule


# }}}
