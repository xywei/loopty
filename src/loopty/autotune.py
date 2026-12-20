"""Verified cost-guided schedule autotuner.

Prunes large candidate spaces statically via :func:`loopty.cost_model.analyze_schedule`
after rejecting any ``IllegalCast`` / ``UnbuildableSchedule`` candidates without
compilation, then compiles and benchmarks only the top-``K`` verified schedules
live against :class:`~loopty.profiler.CalibratedDevice` with roofline-aware
early stopping.

This module sits in core :mod:`loopty` with zero top-level imports of
``loopy``, ``islpy``, ``pyopencl``, or ``loopty.tools``.
"""

from __future__ import annotations

import functools
import hashlib
import inspect
import itertools
import json
import os
import re
import socket
import time
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from loopty.profiler import (
    CalibratedDevice,
    ProfileReport,
    calibrate_device,
    profile_kernel,
)

__all__ = [
    "AutotuneResult",
    "AutotuneSpace",
    "AutotuneTrial",
    "autotune",
]

_CACHE_FORMAT_VERSION = 1
_ABS_POSIX_PATH_RE = re.compile(r"(?<![A-Za-z0-9_])/(?:[\w.\-]+/)+[\w.\-]+")
_ABS_WIN_PATH_RE = re.compile(r"[A-Za-z]:\\[^\s'\"<>|]+")


@dataclass(frozen=True)
class AutotuneSpace:
    """Discrete Cartesian search space of schedule parameters.

    May be constructed from a mapping or keyword arguments::

        AutotuneSpace({"tile_i": (8, 16, 32), "simd": (False, True)})
        AutotuneSpace(tile_i=(8, 16, 32), simd=(False, True))
    """

    params: dict[str, tuple[Any, ...]] = field(default_factory=dict)

    def __init__(
        self,
        params: Mapping[str, Sequence[Any]] | None = None,
        **kwargs: Sequence[Any],
    ) -> None:
        merged: dict[str, tuple[Any, ...]] = {}
        if params is not None:
            for k, vals in params.items():
                merged[str(k)] = tuple(vals)
        for k, vals in kwargs.items():
            merged[str(k)] = tuple(vals)
        for k, tup in merged.items():
            if not tup:
                raise ValueError(f"AutotuneSpace axis {k!r} must be non-empty")
        object.__setattr__(self, "params", merged)

    def __len__(self) -> int:
        if not self.params:
            return 1
        total = 1
        for vals in self.params.values():
            total *= len(vals)
        return total

    def candidates(self, max_candidates: int | None = None) -> list[dict[str, Any]]:
        """Enumerate deterministic candidate configs (capped by ``max_candidates``)."""
        if not self.params:
            return [{}]
        keys = list(self.params.keys())
        value_lists = [self.params[k] for k in keys]
        out: list[dict[str, Any]] = []
        for combo in itertools.product(*value_lists):
            out.append(dict(zip(keys, combo, strict=True)))
            if max_candidates is not None and len(out) >= max_candidates:
                break
        return out


@dataclass(frozen=True)
class AutotuneTrial:
    """Audit record for a single candidate configuration."""

    config: dict[str, Any]
    # "benchmarked", "pruned", "rejected_illegal_cast",
    # "rejected_unbuildable", "rejected_parity", "rejected_error"
    status: str
    reason: str = ""
    static_score: float | None = None
    median_ms: float | None = None
    roofline_fraction: float | None = None
    profile: ProfileReport | None = None


@dataclass(frozen=True)
class AutotuneResult:
    """Result of verified cost-guided schedule autotuning."""

    best_config: dict[str, Any]
    best_schedule: Any
    best_compiled: Any
    best_ms: float
    baseline_ms: float | None
    speedup: float | None
    best_profile: ProfileReport
    device: CalibratedDevice
    trials: tuple[AutotuneTrial, ...]
    stopped_early: bool = False
    stop_reason: str = ""
    cache_hit: bool = False

    @property
    def n_benchmarked(self) -> int:
        return sum(1 for t in self.trials if t.status == "benchmarked")

    @property
    def n_pruned(self) -> int:
        return sum(1 for t in self.trials if t.status == "pruned")

    @property
    def n_rejected(self) -> int:
        return sum(1 for t in self.trials if t.status.startswith("rejected_"))

    @property
    def n_rejected_parity(self) -> int:
        return sum(1 for t in self.trials if t.status == "rejected_parity")

    def summary(self) -> str:
        """Render a concise Markdown summary and full trial audit table."""
        sp_s = f"{self.speedup:.2f}x" if self.speedup is not None else "n/a"
        base_s = f"{self.baseline_ms:.3f} ms" if self.baseline_ms is not None else "n/a"
        rf_pct = (
            f"{100.0 * self.best_profile.roofline_fraction:.1f}%"
            if self.best_profile.roofline_fraction is not None
            else "n/a"
        )
        lines = [
            f"### Autotune Result (`{self.best_profile.name}` on "
            f"`{self.device.device_label}`)",
            "",
            f"- Best config: `{self.best_config}`",
            f"- Best median: **{self.best_ms:.3f} ms** (baseline: {base_s}, "
            f"speedup: **{sp_s}**, roofline: {rf_pct})",
            f"- Search audit: **{len(self.trials)}** total = "
            f"**{self.n_benchmarked}** benchmarked, "
            f"**{self.n_pruned}** statically pruned, "
            f"**{self.n_rejected}** rejected",
        ]
        if self.cache_hit:
            lines.append("- Cache: **hit** (reloaded from disk cache)")
        if self.stopped_early:
            lines.append(f"- Early stop: {self.stop_reason}")
        lines.extend(
            [
                "",
                "| # | Config | Status | Static Score | Med ms | Reason |",
                "| ---: | --- | --- | ---: | ---: | --- |",
            ]
        )
        for idx, tr in enumerate(self.trials, start=1):
            sc_s = f"{tr.static_score:.2f}" if tr.static_score is not None else "-"
            ms_s = f"{tr.median_ms:.3f}" if tr.median_ms is not None else "-"
            reason_s = tr.reason.splitlines()[0][:64] if tr.reason else ""
            lines.append(
                f"| {idx} | `{tr.config}` | {tr.status} | {sc_s} | {ms_s} | "
                f"{reason_s} |"
            )
        return "\n".join(lines)


def _default_kernel_builder(
    kernel_obj: Any, target: str
) -> Callable[[dict[str, Any]], Any]:
    """Build a schedule for a ``@kernel`` from generic config keys."""
    from loopty.schedule import Schedule

    term = kernel_obj.term
    last_stmt = term.stmts[-1]
    out_name = last_stmt.assignee.array
    out_inames = tuple(last_stmt.inames)

    def _build(cfg: dict[str, Any]) -> Any:
        sched = Schedule(kernel_obj, target=target)
        out_handle = getattr(kernel_obj, out_name)

        # Optional tile splitting: `tile_<axis>` or `tile` on outermost axis
        split_axes: list[str] = []
        for axis in out_inames:
            factor = cfg.get(f"tile_{axis}")
            if factor is not None and int(factor) > 1:
                sched = sched.split(getattr(out_handle, axis), int(factor))
                split_axes.append(axis)
        if (
            "tile" in cfg
            and cfg["tile"] is not None
            and int(cfg["tile"]) > 1
            and out_inames
        ):
            axis0 = out_inames[0]
            if axis0 not in split_axes:
                sched = sched.split(getattr(out_handle, axis0), int(cfg["tile"]))
                split_axes.append(axis0)

        # Optional parallelization on C target
        if target == "c" and cfg.get("parallel"):
            par_axis = cfg.get("parallel_axis") or (
                out_inames[0] if out_inames else None
            )
            if par_axis is not None:
                h = getattr(out_handle, par_axis)
                loop = h.outer if par_axis in split_axes else h
                sched = sched.parallel(loop)

        # Optional SIMD vectorization on C target
        if target == "c" and (cfg.get("vectorize") or cfg.get("simd")):
            vec_axis = cfg.get("simd_axis") or (out_inames[-1] if out_inames else None)
            if vec_axis is not None:
                h = getattr(out_handle, vec_axis)
                loop = h.inner if vec_axis in split_axes else h
                sched = sched.simd(loop)

        # Optional unrolling
        unroll = cfg.get("unroll")
        if unroll and out_inames:
            unr_axis = cfg.get("unroll_axis") or out_inames[-1]
            h = getattr(out_handle, unr_axis)
            loop = h.inner if unr_axis in split_axes else h
            if isinstance(unroll, bool):
                if unr_axis in split_axes:
                    sched = sched.tag({loop: "unr"})
            elif isinstance(unroll, int) and unroll > 1:
                if unr_axis not in split_axes:
                    sched = sched.split(h, int(unroll))
                    loop = h.inner
                sched = sched.tag({loop: "unr"})

        # Optional Split-K on first reduction loop
        split_k = cfg.get("split_k")
        if split_k is not None and int(split_k) > 1:
            red_axes = [
                iname
                for iname in getattr(out_handle, "_reduction_inames", ())
            ]
            if red_axes:
                sched = sched.split_reduce(
                    getattr(out_handle, red_axes[0]), parts=int(split_k)
                )

        if target == "c" and cfg.get("host_isa", True):
            sched = sched.with_host_isa()
        return sched

    return _build


def _static_rank_score(
    sched: Any, target: str, *, flops: float | None = None
) -> tuple[bool, float, str]:
    """Return ``(ok, score, reason)`` via cost model without compiling."""
    from loopty.cost_model import PerformanceWarning, analyze_schedule

    ok_build, build_reason = sched.buildable
    if not ok_build:
        return False, -1e9, build_reason

    non_deriv_refuted = [
        f
        for f in sched.facts()
        if f.status.value == "refuted" and f.kind != "derivation"
    ]
    if non_deriv_refuted:
        return False, -1e9, f"refuted obligation: {non_deriv_refuted[0].kind}"

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PerformanceWarning)
        rep = analyze_schedule(sched)

    if not rep.buildable:
        return False, -1e9, rep.error or "cost model marked unbuildable"

    score = float(rep.score)
    if target == "c":
        # Inspect actual Loopy iname tags and schedule history so static ranking
        # genuinely distinguishes parallel, SIMD, unrolled, and tiled C schedules.
        score += 5.0 * float(rep.vectorized_loops) - 2.0 * float(
            rep.unvectorized_reductions
        )
        code = getattr(sched, "_code", None)
        if code is not None:
            entry = code.default_entrypoint
            has_omp = False
            has_simd = False
            has_unr = False
            for iname_obj in entry.inames.values():
                for tag in iname_obj.tags:
                    tname = type(tag).__name__
                    tlow = tname.lower()
                    if "hostthreads" in tlow or (
                        "openmp" in tlow and "simd" not in tlow
                    ):
                        has_omp = True
                    elif "simd" in tlow or "vectorize" in tlow:
                        has_simd = True
                    elif "unroll" in tlow:
                        has_unr = True
            history = " ".join(str(step) for step in getattr(sched, "history", ()))
            if "simd(" in history:
                has_simd = True
            if "parallel(" in history:
                has_omp = True
            if has_omp:
                # Guard against OpenMP thread-pool wakeup overhead on tiny workloads
                score += 8.0 if (flops is None or flops >= 2.0e7) else -2.0
            if has_simd:
                score += 12.0
            if has_unr:
                score += 2.0
        else:
            history = " ".join(str(step) for step in getattr(sched, "history", ()))
        if "with_host_isa" in history:
            score += 3.0
        if "expand_reduction" in history:
            score += 12.0
        if "split(" in history:
            score += 2.0
    return True, score, ""


def _compile_runnable(runnable: Any, *, target: str, queue: Any) -> Any:
    if target == "opencl":
        return runnable.compiled(queue)
    return runnable.compiled()


# {{{ Parity verification helpers


def _copy_inputs_for_parity(
    inputs: Mapping[str, Any], *, queue: Any = None
) -> dict[str, Any]:
    """Create an isolated deep copy of kernel inputs for parity evaluation."""
    from loopty.arr import Arr

    out: dict[str, Any] = {}
    for k, v in inputs.items():
        if isinstance(v, Arr):
            out[k] = v.copy()
        elif isinstance(v, np.ndarray):
            out[k] = v.copy()
        elif hasattr(v, "clone") and callable(v.clone):
            out[k] = v.clone()
        elif hasattr(v, "values") and hasattr(v, "offsets"):
            # loopty.compiled.Rows
            out[k] = type(v)(
                _copy_inputs_for_parity({"v": v.values}, queue=queue)["v"],
                offsets=_copy_inputs_for_parity({"o": v.offsets}, queue=queue)["o"],
            )
        elif hasattr(v, "copy") and callable(v.copy):
            if queue is not None:
                try:
                    out[k] = v.copy(queue=queue)
                except TypeError:
                    out[k] = v.copy()
            else:
                out[k] = v.copy()
        else:
            out[k] = v
    return out


def _to_host_ndarray(val: Any) -> np.ndarray | None:
    """Convert an array-like kernel argument or output to a host ``np.ndarray``."""
    if isinstance(val, np.ndarray):
        return val
    if hasattr(val, "cells") and getattr(val, "domain", None) is not None:
        return np.asarray(val.cells())
    if hasattr(val, "detach") and hasattr(val, "cpu"):
        return np.asarray(val.detach().cpu().numpy())
    if hasattr(val, "numpy") and callable(val.numpy):
        return np.asarray(val.numpy())
    if hasattr(val, "values") and hasattr(val, "offsets"):
        return _to_host_ndarray(val.values)
    if hasattr(val, "get") and callable(val.get):
        return np.asarray(val.get())
    return None


def _sync_target(*, eff_target: str, queue: Any) -> None:
    if eff_target == "opencl" and queue is not None:
        queue.finish()
    elif eff_target == "cuda":
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.synchronize()
        except ImportError:
            pass


def _extract_host_outputs(
    run_inputs: Mapping[str, Any], ret: Any
) -> dict[str, np.ndarray]:
    """Collect host ``np.ndarray`` snapshots for all array arguments/outputs."""
    out: dict[str, np.ndarray] = {}
    for k, v in run_inputs.items():
        arr = _to_host_ndarray(v)
        if arr is not None:
            out[str(k)] = arr.copy()
    if isinstance(ret, Mapping):
        for k, v in ret.items():
            arr = _to_host_ndarray(v)
            if arr is not None:
                out[str(k)] = arr.copy()
    return out


def _can_run_native_fast(
    kernel_obj: Any, inputs: Mapping[str, Any], *, flops: float | None
) -> bool:
    """Return True when native Python execution of ``kernel_obj`` will be fast."""
    if not callable(kernel_obj):
        return False
    if flops is not None and flops > 50_000:
        return False
    from loopty.arr import Arr

    has_reduction = False
    term = getattr(kernel_obj, "term", None)
    if term is not None:
        for stmt in getattr(term, "stmts", ()):
            if "Reduction(" in repr(getattr(stmt, "expr", "")):
                has_reduction = True
                break
    elem_limit = 256 if has_reduction else 2048
    for v in inputs.values():
        if isinstance(v, Arr):
            arr = _to_host_ndarray(v)
            if arr is None or arr.size > elem_limit:
                return False
        elif isinstance(v, np.ndarray):
            # Plain ndarrays lack `.dom` for `@kernel` native execution; allow
            # custom callable stand-ins only when small.
            if v.size > elem_limit:
                return False
        elif hasattr(v, "get") or hasattr(v, "detach"):
            return False
    return True


def _unwrap_schedule_source(sched: Any) -> Any:
    from loopty.schedule import Schedule

    src = getattr(sched, "source", None)
    while isinstance(src, Schedule):
        src = getattr(src, "source", None)
    return src


def _compute_reference_outputs(
    *,
    kernel_or_builder: Any,
    is_kernel: bool,
    baseline_schedule: Any,
    base_sched: Any,
    survivors: Sequence[tuple[float, int, dict[str, Any], Any, Any]],
    inputs: Mapping[str, Any],
    target: str,
    eff_target: str,
    queue: Any,
    flops: float | None,
) -> dict[str, np.ndarray]:
    """Compute golden reference outputs from native Python or baseline schedule."""
    from loopty.cost_model import PerformanceWarning
    from loopty.schedule import Schedule

    # 1. Explicit baseline_schedule supplied by caller takes highest precedence.
    if baseline_schedule is not None:
        ref_inputs = _copy_inputs_for_parity(inputs, queue=queue)
        if hasattr(baseline_schedule, "compiled") and not callable(baseline_schedule):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", PerformanceWarning)
                ref_comp = _compile_runnable(
                    baseline_schedule, target=eff_target, queue=queue
                )
                ret = ref_comp(**ref_inputs)
            _sync_target(eff_target=eff_target, queue=queue)
            return _extract_host_outputs(ref_inputs, ret)
        if callable(baseline_schedule):
            ret = baseline_schedule(**ref_inputs)
            _sync_target(eff_target=eff_target, queue=queue)
            return _extract_host_outputs(ref_inputs, ret)

    # 2. Direct @kernel: prefer native Python on small host workloads, otherwise
    #    run compiled unscheduled baseline schedule.
    if is_kernel:
        if eff_target == "c" and _can_run_native_fast(
            kernel_or_builder, inputs, flops=flops
        ):
            ref_inputs = _copy_inputs_for_parity(inputs, queue=queue)
            try:
                ret = kernel_or_builder(**ref_inputs)
                return _extract_host_outputs(ref_inputs, ret)
            except (AttributeError, TypeError):
                pass
        if base_sched is not None and getattr(base_sched, "buildable", (False, ""))[0]:
            ref_inputs = _copy_inputs_for_parity(inputs, queue=queue)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", PerformanceWarning)
                ref_comp = _compile_runnable(
                    base_sched, target=eff_target, queue=queue
                )
                ret = ref_comp(**ref_inputs)
            _sync_target(eff_target=eff_target, queue=queue)
            return _extract_host_outputs(ref_inputs, ret)
        if callable(kernel_or_builder):
            ref_inputs = _copy_inputs_for_parity(inputs, queue=queue)
            ret = kernel_or_builder(**ref_inputs)
            return _extract_host_outputs(ref_inputs, ret)

    # 3. Custom builder without explicit baseline_schedule: derive reference from
    #    the underlying kernel source of the first survivor if available.
    if survivors:
        first_sched = survivors[0][3]
        src = _unwrap_schedule_source(first_sched)
        if src is not None:
            if eff_target == "c" and _can_run_native_fast(src, inputs, flops=flops):
                ref_inputs = _copy_inputs_for_parity(inputs, queue=queue)
                try:
                    ret = src(**ref_inputs)
                    return _extract_host_outputs(ref_inputs, ret)
                except (AttributeError, TypeError):
                    pass
            try:
                unsched = Schedule(src, target=target)
                if getattr(unsched, "buildable", (False, ""))[0]:
                    ref_inputs = _copy_inputs_for_parity(inputs, queue=queue)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", PerformanceWarning)
                        ref_comp = _compile_runnable(
                            unsched, target=eff_target, queue=queue
                        )
                        ret = ref_comp(**ref_inputs)
                    _sync_target(eff_target=eff_target, queue=queue)
                    return _extract_host_outputs(ref_inputs, ret)
            except Exception:  # noqa: BLE001
                pass

    raise RuntimeError(
        "autotune(verify_parity=True) could not compute reference outputs; "
        "pass a @kernel or an explicit baseline_schedule"
    )


def _check_parity(
    comp: Any,
    inputs: Mapping[str, Any],
    ref_outputs: Mapping[str, np.ndarray],
    *,
    eff_target: str,
    queue: Any,
    rtol: float,
    atol: float,
) -> tuple[bool, str]:
    """Run ``comp`` once on isolated inputs and compare against ``ref_outputs``."""
    parity_inputs = _copy_inputs_for_parity(inputs, queue=queue)
    ret = comp(**parity_inputs)
    _sync_target(eff_target=eff_target, queue=queue)
    got_outputs = _extract_host_outputs(parity_inputs, ret)

    for key in sorted(ref_outputs):
        if key not in got_outputs:
            return False, f"missing output {key!r} during parity verification"
        got = np.asarray(got_outputs[key])
        ref = np.asarray(ref_outputs[key])
        if got.shape != ref.shape:
            return (
                False,
                f"output {key!r} shape mismatch: got {got.shape}, expected {ref.shape}",
            )
        if got.size == 0:
            continue
        is_exact_kind = (
            np.issubdtype(ref.dtype, np.integer)
            or np.issubdtype(ref.dtype, np.bool_)
        ) and (
            np.issubdtype(got.dtype, np.integer)
            or np.issubdtype(got.dtype, np.bool_)
        )
        if is_exact_kind:
            if not np.array_equal(got, ref):
                diff = np.abs(got.astype(np.int64) - ref.astype(np.int64))
                max_abs = int(np.max(diff))
                return (
                    False,
                    f"output {key!r} failed exact parity (max_abs={max_abs})",
                )
        else:
            if not np.allclose(got, ref, rtol=rtol, atol=atol, equal_nan=False):
                got_f = got.astype(np.float64, copy=False)
                ref_f = ref.astype(np.float64, copy=False)
                if not np.all(np.isfinite(got_f)) or not np.all(np.isfinite(ref_f)):
                    return (
                        False,
                        f"output {key!r} failed parity: non-finite values "
                        f"(rtol={rtol:g}, atol={atol:g})",
                    )
                abs_diff = np.abs(got_f - ref_f)
                max_abs = float(np.max(abs_diff))
                denom = np.maximum(np.abs(ref_f), 1e-12)
                max_rel = float(np.max(abs_diff / denom))
                return (
                    False,
                    f"output {key!r} failed parity: max_abs={max_abs:.3e}, "
                    f"max_rel={max_rel:.3e} (rtol={rtol:g}, atol={atol:g})",
                )
    return True, ""


# }}}


# {{{ Persistent neutral JSON disk cache helpers


def _json_safe(value: Any) -> Any:
    """Convert Python/NumPy primitives into JSON-serializable values."""
    if value is None or isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, tuple | list):
        return [_json_safe(v) for v in value]
    return repr(value)


def _canonical_json(value: Any) -> str:
    return json.dumps(_json_safe(value), sort_keys=True, separators=(",", ":"))


def _sanitize_neutral_text(text: str) -> str:
    """Redact local filesystem paths and hostnames before writing cache JSON."""
    if not text:
        return ""
    out = text
    home = os.path.expanduser("~")
    if home and len(home) > 1 and home in out:
        out = out.replace(home, "<home>")
    try:
        host = socket.gethostname()
        if host and len(host) >= 3 and host in out:
            out = out.replace(host, "<host>")
    except OSError:
        pass
    out = _ABS_POSIX_PATH_RE.sub("<path>", out)
    out = _ABS_WIN_PATH_RE.sub("<path>", out)
    return out


def _term_fingerprint(term: Any) -> str:
    """Path-independent SHA-256 fingerprint of a Loopty ``Term``."""
    try:
        from loopty.build_cache import digest as term_digest

        d = term_digest(term)
        if d is not None:
            return hashlib.sha256(str(d).encode("utf-8")).hexdigest()[:24]
    except Exception:  # noqa: BLE001
        pass

    h = hashlib.sha256()
    h.update(str(getattr(term, "name", "")).encode("utf-8"))
    h.update(b"|")
    h.update(repr(getattr(term, "sizes", ())).encode("utf-8"))
    for pname, ptype in getattr(term, "params", ()):
        h.update(b"|")
        h.update(str(pname).encode("utf-8"))
        h.update(b":")
        h.update(repr(ptype).encode("utf-8"))
    for stmt in getattr(term, "stmts", ()):
        h.update(b"|")
        h.update(str(getattr(stmt, "id", "")).encode("utf-8"))
        h.update(repr(getattr(stmt, "inames", ())).encode("utf-8"))
        h.update(repr(getattr(stmt, "assignee", "")).encode("utf-8"))
        h.update(repr(getattr(stmt, "expr", "")).encode("utf-8"))
        h.update(str(getattr(stmt, "kind", "")).encode("utf-8"))
    return h.hexdigest()[:24]


def _kernel_fingerprint(
    kernel_or_builder: Any, *, is_kernel: bool, baseline_schedule: Any
) -> str:
    """Compute a neutral, path-free fingerprint for the tuned kernel or builder."""
    if is_kernel and hasattr(kernel_or_builder, "term"):
        return _term_fingerprint(kernel_or_builder.term)

    h = hashlib.sha256()
    fn: Any = kernel_or_builder
    bound_args: tuple[Any, ...] = ()
    bound_kw: dict[str, Any] = {}
    while isinstance(fn, functools.partial):
        bound_args = fn.args + bound_args
        bound_kw = {**fn.keywords, **bound_kw}
        fn = fn.func

    unwrapped = inspect.unwrap(fn) if callable(fn) else fn
    h.update(str(getattr(unwrapped, "__qualname__", type(unwrapped).__name__)).encode())
    code = getattr(unwrapped, "__code__", None)
    if code is not None:
        h.update(b"|")
        h.update(code.co_code)
        h.update(b"|")
        h.update(_canonical_json(code.co_names).encode("utf-8"))
        h.update(b"|")
        h.update(_canonical_json(code.co_varnames).encode("utf-8"))
        safe_consts = [
            c
            for c in code.co_consts
            if c is None or isinstance(c, bool | int | float | str | bytes | tuple)
        ]
        h.update(b"|")
        h.update(_canonical_json(safe_consts).encode("utf-8"))

    # Hash closure variables that capture kernels/terms/schedules or constants
    try:
        cvars = inspect.getclosurevars(unwrapped)
        for mapping in (cvars.nonlocals, cvars.globals):
            for k in sorted(mapping):
                v = mapping[k]
                if hasattr(v, "term") and getattr(v, "term", None) is not None:
                    h.update(f"|{k}=term:{_term_fingerprint(v.term)}".encode())
                elif isinstance(v, bool | int | float | str):
                    h.update(f"|{k}={_canonical_json(v)}".encode())
    except Exception:  # noqa: BLE001
        pass

    for arg in bound_args:
        if hasattr(arg, "term") and getattr(arg, "term", None) is not None:
            h.update(f"|arg=term:{_term_fingerprint(arg.term)}".encode())
        else:
            h.update(b"|arg=")
            h.update(_canonical_json(arg).encode("utf-8"))
    for k in sorted(bound_kw):
        v = bound_kw[k]
        if hasattr(v, "term") and getattr(v, "term", None) is not None:
            h.update(f"|kw:{k}=term:{_term_fingerprint(v.term)}".encode())
        else:
            h.update(f"|kw:{k}=".encode())
            h.update(_canonical_json(v).encode("utf-8"))

    if baseline_schedule is not None and hasattr(baseline_schedule, "term"):
        h.update(b"|base=")
        h.update(_term_fingerprint(baseline_schedule.term).encode("utf-8"))

    return h.hexdigest()[:24]


def _space_hash(candidates: Sequence[Mapping[str, Any]], *, top_k: int) -> str:
    payload = {
        "candidates": [_json_safe(c) for c in candidates],
        "top_k": int(top_k),
    }
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()[:24]


def _cache_file_path(
    cache_dir: Path | str,
    *,
    kernel_fp: str,
    space_hash: str,
    eff_target: str,
    device_fp: str,
) -> Path:
    key_raw = f"{kernel_fp}|{space_hash}|{eff_target}|{device_fp}"
    key_hash = hashlib.sha256(key_raw.encode("utf-8")).hexdigest()[:24]
    safe_target = re.sub(r"[^A-Za-z0-9_.-]+", "_", eff_target)
    return Path(cache_dir) / f"autotune_{safe_target}_{key_hash}.json"


def _profile_to_dict(prof: ProfileReport) -> dict[str, Any]:
    return {
        "name": _sanitize_neutral_text(str(prof.name)),
        "target": str(prof.target),
        "median_ms": float(prof.median_ms),
        "p10_ms": float(prof.p10_ms),
        "p90_ms": float(prof.p90_ms),
        "achieved_gbs": (
            float(prof.achieved_gbs) if prof.achieved_gbs is not None else None
        ),
        "achieved_gflops": (
            float(prof.achieved_gflops) if prof.achieved_gflops is not None else None
        ),
        "bw_roofline_pct": (
            float(prof.bw_roofline_pct) if prof.bw_roofline_pct is not None else None
        ),
        "compute_roofline_pct": (
            float(prof.compute_roofline_pct)
            if prof.compute_roofline_pct is not None
            else None
        ),
        "roofline_fraction": (
            float(prof.roofline_fraction)
            if prof.roofline_fraction is not None
            else None
        ),
        "ablation_ratio": (
            float(prof.ablation_ratio) if prof.ablation_ratio is not None else None
        ),
        "diagnosis": _sanitize_neutral_text(str(prof.diagnosis)),
    }


def _profile_from_dict(
    data: Mapping[str, Any], device: CalibratedDevice
) -> ProfileReport:
    return ProfileReport(
        name=str(data["name"]),
        target=str(data["target"]),
        median_ms=float(data["median_ms"]),
        p10_ms=float(data["p10_ms"]),
        p90_ms=float(data["p90_ms"]),
        achieved_gbs=(
            float(data["achieved_gbs"])
            if data.get("achieved_gbs") is not None
            else None
        ),
        achieved_gflops=(
            float(data["achieved_gflops"])
            if data.get("achieved_gflops") is not None
            else None
        ),
        bw_roofline_pct=(
            float(data["bw_roofline_pct"])
            if data.get("bw_roofline_pct") is not None
            else None
        ),
        compute_roofline_pct=(
            float(data["compute_roofline_pct"])
            if data.get("compute_roofline_pct") is not None
            else None
        ),
        roofline_fraction=(
            float(data["roofline_fraction"])
            if data.get("roofline_fraction") is not None
            else None
        ),
        ablation_ratio=(
            float(data["ablation_ratio"])
            if data.get("ablation_ratio") is not None
            else None
        ),
        diagnosis=str(data.get("diagnosis", "")),
        device=device,
    )


def _load_cached_result(
    cache_file: Path,
    *,
    kernel_fp: str,
    space_hash: str,
    eff_target: str,
    dev: CalibratedDevice,
    candidates: Sequence[dict[str, Any]],
    builder: Callable[[dict[str, Any]], Any],
    queue: Any,
    verify_parity: bool,
    rtol: float,
    atol: float,
) -> AutotuneResult | None:
    """Attempt to reload and recompile the winning config from ``cache_file``."""
    if not cache_file.is_file():
        return None
    try:
        loaded = json.loads(cache_file.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None
    if not isinstance(loaded, dict):
        return None
    if loaded.get("format_version") != _CACHE_FORMAT_VERSION:
        return None
    if (
        loaded.get("kernel_fingerprint") != kernel_fp
        or loaded.get("space_hash") != space_hash
        or loaded.get("target") != eff_target
        or loaded.get("device_fingerprint") != dev.fingerprint
    ):
        return None
    if verify_parity:
        if loaded.get("verified_parity") is not True:
            return None
        cached_rtol = loaded.get("rtol")
        cached_atol = loaded.get("atol")
        if (
            cached_rtol is None
            or cached_atol is None
            or float(cached_rtol) > rtol
            or float(cached_atol) > atol
        ):
            return None

    raw_cfg = loaded.get("best_config")
    if not isinstance(raw_cfg, dict):
        return None

    # Restore exact Python value types (e.g. tuples) from the live space if present
    best_cfg: dict[str, Any] = dict(raw_cfg)
    raw_canon = _canonical_json(raw_cfg)
    for cand in candidates:
        if _canonical_json(cand) == raw_canon:
            best_cfg = dict(cand)
            break

    from loopty.cost_model import PerformanceWarning

    try:
        built = builder(best_cfg)
        if isinstance(built, tuple) and len(built) == 2:
            best_sched, best_plan = built
        else:
            best_sched, best_plan = built, None
        runnable = best_plan if best_plan is not None else best_sched
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", PerformanceWarning)
            best_comp = _compile_runnable(runnable, target=eff_target, queue=queue)
        best_prof = _profile_from_dict(loaded["best_profile"], dev)
    except Exception:  # noqa: BLE001
        return None

    restored_trials: list[AutotuneTrial] = []
    for item in loaded.get("trials", ()):
        if not isinstance(item, dict):
            continue
        t_cfg = item.get("config", {})
        t_status = str(item.get("status", ""))
        restored_trials.append(
            AutotuneTrial(
                config=dict(t_cfg) if isinstance(t_cfg, dict) else {},
                status=t_status,
                reason=str(item.get("reason", "")),
                static_score=(
                    float(item["static_score"])
                    if item.get("static_score") is not None
                    else None
                ),
                median_ms=(
                    float(item["median_ms"])
                    if item.get("median_ms") is not None
                    else None
                ),
                roofline_fraction=(
                    float(item["roofline_fraction"])
                    if item.get("roofline_fraction") is not None
                    else None
                ),
                profile=(
                    best_prof
                    if t_status == "benchmarked"
                    and _canonical_json(t_cfg) == raw_canon
                    else None
                ),
            )
        )

    return AutotuneResult(
        best_config=best_cfg,
        best_schedule=best_sched,
        best_compiled=best_comp,
        best_ms=float(loaded["best_ms"]),
        baseline_ms=(
            float(loaded["baseline_ms"])
            if loaded.get("baseline_ms") is not None
            else None
        ),
        speedup=(
            float(loaded["speedup"]) if loaded.get("speedup") is not None else None
        ),
        best_profile=best_prof,
        device=dev,
        trials=tuple(restored_trials),
        stopped_early=bool(loaded.get("stopped_early", False)),
        stop_reason=str(loaded.get("stop_reason", "")),
        cache_hit=True,
    )


def _save_cached_result(
    cache_file: Path,
    result: AutotuneResult,
    *,
    kernel_fp: str,
    space_hash: str,
    eff_target: str,
    dev: CalibratedDevice,
    verify_parity: bool,
    rtol: float,
    atol: float,
) -> None:
    """Persist ``result`` to ``cache_file`` in neutral JSON (zero paths/hostnames)."""
    payload: dict[str, Any] = {
        "format_version": _CACHE_FORMAT_VERSION,
        "kernel_fingerprint": kernel_fp,
        "space_hash": space_hash,
        "target": eff_target,
        "device_fingerprint": dev.fingerprint,
        "device_label": _sanitize_neutral_text(dev.device_label),
        "best_config": _json_safe(result.best_config),
        "best_ms": float(result.best_ms),
        "baseline_ms": (
            float(result.baseline_ms) if result.baseline_ms is not None else None
        ),
        "speedup": float(result.speedup) if result.speedup is not None else None,
        "best_profile": _profile_to_dict(result.best_profile),
        "trials": [
            {
                "config": _json_safe(tr.config),
                "status": tr.status,
                "reason": _sanitize_neutral_text(tr.reason),
                "static_score": (
                    float(tr.static_score) if tr.static_score is not None else None
                ),
                "median_ms": (
                    float(tr.median_ms) if tr.median_ms is not None else None
                ),
                "roofline_fraction": (
                    float(tr.roofline_fraction)
                    if tr.roofline_fraction is not None
                    else None
                ),
            }
            for tr in result.trials
        ],
        "stopped_early": bool(result.stopped_early),
        "stop_reason": _sanitize_neutral_text(result.stop_reason),
        "verified_parity": bool(verify_parity),
        "rtol": float(rtol) if verify_parity else None,
        "atol": float(atol) if verify_parity else None,
        "cached_at": round(time.time(), 3),
    }
    try:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_file.with_name(f".{cache_file.name}.{os.getpid()}.tmp")
        tmp.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        tmp.replace(cache_file)
    except OSError:
        pass


# }}}


def autotune(
    kernel_or_builder: Any,
    inputs: Mapping[str, Any],
    *,
    space: AutotuneSpace,
    target: str = "c",
    queue: Any = None,
    top_k: int = 5,
    max_candidates: int = 32,
    stop_roofline_fraction: float = 0.75,
    min_improvement: float = 0.05,
    device_profile: CalibratedDevice | None = None,
    flops: float | None = None,
    bytes_moved: float | None = None,
    warmup: int = 2,
    repeats: int = 5,
    baseline_schedule: Any = None,
    verify_parity: bool = False,
    rtol: float = 1e-4,
    atol: float = 1e-5,
    cache_dir: Path | str | None = None,
) -> AutotuneResult:
    """Verified, cost-model-pruned autotuning over ``space``.

    1. Builds each candidate schedule and statically rejects ``IllegalCast``,
       ``UnbuildableSchedule``, or refuted obligations before any compilation.
    2. Ranks valid survivors via :func:`loopty.cost_model.analyze_schedule`
       and prunes all but the top ``top_k``.
    3. Compiles and benchmarks only the top ``top_k`` against
       :class:`~loopty.profiler.CalibratedDevice`, stopping early when
       ``roofline_fraction >= stop_roofline_fraction`` or after marginal gain
       plateaus below ``min_improvement``.
    4. When ``verify_parity=True``, validates each compiled top-``K`` candidate
       against native Python / baseline outputs within ``(rtol, atol)``,
       rejecting mismatches with status ``"rejected_parity"``.
    5. When ``cache_dir`` is provided, persists and reloads the winning config
       by ``(kernel_fingerprint, space_hash, target, device_fingerprint)`` in
       neutral JSON with zero private hostnames or file paths.
    """
    from loopty.cost_model import PerformanceWarning
    from loopty.schedule import IllegalCast, Schedule, UnbuildableSchedule

    eff_target = "cuda" if (target == "cuda" or target.startswith("cuda:")) else target
    is_kernel = hasattr(kernel_or_builder, "term") and not isinstance(
        kernel_or_builder, Schedule
    )
    builder: Callable[[dict[str, Any]], Any] = (
        _default_kernel_builder(kernel_or_builder, target)
        if is_kernel
        else kernel_or_builder
    )
    dev = (
        device_profile
        if device_profile is not None
        else calibrate_device(eff_target, device=queue)
    )
    candidates = space.candidates(max_candidates=max_candidates)

    cache_file: Path | None = None
    kernel_fp = ""
    s_hash = ""
    if cache_dir is not None:
        kernel_fp = _kernel_fingerprint(
            kernel_or_builder, is_kernel=is_kernel, baseline_schedule=baseline_schedule
        )
        s_hash = _space_hash(candidates, top_k=top_k)
        cache_file = _cache_file_path(
            cache_dir,
            kernel_fp=kernel_fp,
            space_hash=s_hash,
            eff_target=eff_target,
            device_fp=dev.fingerprint,
        )
        cached = _load_cached_result(
            cache_file,
            kernel_fp=kernel_fp,
            space_hash=s_hash,
            eff_target=eff_target,
            dev=dev,
            candidates=candidates,
            builder=builder,
            queue=queue,
            verify_parity=verify_parity,
            rtol=rtol,
            atol=atol,
        )
        if cached is not None:
            return cached

    # Optional baseline timing for speedup reporting
    baseline_ms: float | None = None
    base_sched = baseline_schedule
    if base_sched is None and is_kernel:
        base_sched = Schedule(kernel_or_builder, target=target)
    if base_sched is not None and getattr(base_sched, "buildable", (False, ""))[0]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", PerformanceWarning)
            base_prof = profile_kernel(
                base_sched,
                inputs,
                target=eff_target,
                queue=queue,
                device_profile=dev,
                flops=flops,
                bytes_moved=bytes_moved,
                warmup=warmup,
                repeats=repeats,
            )
            baseline_ms = base_prof.median_ms

    # Stage 1: build + static verification + cost-model scoring (zero compiles)
    rejected_trials: list[AutotuneTrial] = []
    survivors: list[tuple[float, int, dict[str, Any], Any, Any]] = []
    for idx, cfg in enumerate(candidates):
        try:
            built = builder(cfg)
            if isinstance(built, tuple) and len(built) == 2:
                sched, plan = built
            else:
                sched, plan = built, None
        except IllegalCast as exc:
            rejected_trials.append(
                AutotuneTrial(cfg, "rejected_illegal_cast", str(exc))
            )
            continue
        except UnbuildableSchedule as exc:
            rejected_trials.append(
                AutotuneTrial(cfg, "rejected_unbuildable", str(exc))
            )
            continue
        except Exception as exc:  # noqa: BLE001
            rejected_trials.append(AutotuneTrial(cfg, "rejected_error", str(exc)))
            continue

        ok_static, score, reason = _static_rank_score(sched, eff_target, flops=flops)
        if not ok_static:
            rejected_trials.append(
                AutotuneTrial(cfg, "rejected_unbuildable", reason)
            )
            continue
        survivors.append((score, idx, cfg, sched, plan))

    if not survivors:
        reasons = "; ".join(
            f"{t.config}: {t.status} ({t.reason})" for t in rejected_trials[:5]
        )
        raise RuntimeError(
            f"autotune found 0 valid schedules out of {len(rejected_trials)} "
            f"candidates: {reasons}"
        )

    # Highest static score first (stable tie-break by original index)
    survivors.sort(key=lambda item: (-item[0], item[1]))
    selected = survivors[: max(1, top_k)]
    pruned = survivors[max(1, top_k) :]

    trials: list[AutotuneTrial] = []
    for score, _idx, cfg, _sched, _plan in pruned:
        trials.append(
            AutotuneTrial(
                config=cfg,
                status="pruned",
                reason="below static top_k cutoff",
                static_score=score,
            )
        )

    # Optional golden reference computation for numerical parity gate
    ref_outputs: dict[str, np.ndarray] | None = None
    if verify_parity:
        ref_outputs = _compute_reference_outputs(
            kernel_or_builder=kernel_or_builder,
            is_kernel=is_kernel,
            baseline_schedule=baseline_schedule,
            base_sched=base_sched,
            survivors=survivors,
            inputs=inputs,
            target=target,
            eff_target=eff_target,
            queue=queue,
            flops=flops,
        )

    # Stage 2: compile, verify parity (optional) & benchmark top_k
    best_entry: tuple[dict[str, Any], Any, Any, ProfileReport] | None = None
    stopped_early = False
    stop_reason = ""
    no_improve_streak = 0
    benchmarked_count = 0

    for score, _idx, cfg, sched, plan in selected:
        if stopped_early:
            trials.append(
                AutotuneTrial(
                    config=cfg,
                    status="pruned",
                    reason=f"skipped after early stop ({stop_reason})",
                    static_score=score,
                )
            )
            continue

        runnable = plan if plan is not None else sched
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", PerformanceWarning)
                comp = _compile_runnable(runnable, target=eff_target, queue=queue)
        except Exception as exc:  # noqa: BLE001
            trials.append(
                AutotuneTrial(
                    config=cfg,
                    status="rejected_error",
                    reason=str(exc),
                    static_score=score,
                )
            )
            continue

        if verify_parity and ref_outputs is not None:
            try:
                ok_parity, parity_reason = _check_parity(
                    comp,
                    inputs,
                    ref_outputs,
                    eff_target=eff_target,
                    queue=queue,
                    rtol=rtol,
                    atol=atol,
                )
            except Exception as exc:  # noqa: BLE001
                trials.append(
                    AutotuneTrial(
                        config=cfg,
                        status="rejected_error",
                        reason=str(exc),
                        static_score=score,
                    )
                )
                continue
            if not ok_parity:
                trials.append(
                    AutotuneTrial(
                        config=cfg,
                        status="rejected_parity",
                        reason=parity_reason,
                        static_score=score,
                    )
                )
                continue

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", PerformanceWarning)
                prof = profile_kernel(
                    comp,
                    inputs,
                    target=eff_target,
                    queue=queue,
                    device_profile=dev,
                    flops=flops,
                    bytes_moved=bytes_moved,
                    warmup=warmup,
                    repeats=repeats,
                )
        except Exception as exc:  # noqa: BLE001
            trials.append(
                AutotuneTrial(
                    config=cfg,
                    status="rejected_error",
                    reason=str(exc),
                    static_score=score,
                )
            )
            continue

        if baseline_ms is None:
            baseline_ms = prof.median_ms

        trials.append(
            AutotuneTrial(
                config=cfg,
                status="benchmarked",
                static_score=score,
                median_ms=prof.median_ms,
                roofline_fraction=prof.roofline_fraction,
                profile=prof,
            )
        )

        if best_entry is None:
            best_entry = (cfg, sched, comp, prof)
            no_improve_streak = 0
        else:
            prev_best_ms = best_entry[3].median_ms
            rel_gain = (prev_best_ms - prof.median_ms) / max(prev_best_ms, 1e-12)
            if prof.median_ms < prev_best_ms:
                best_entry = (cfg, sched, comp, prof)
            if rel_gain >= min_improvement:
                no_improve_streak = 0
            else:
                no_improve_streak += 1

        benchmarked_count += 1

        # Roofline early stop
        if (
            prof.roofline_fraction is not None
            and prof.roofline_fraction >= stop_roofline_fraction
        ):
            stopped_early = True
            stop_reason = (
                f"reached {100.0 * prof.roofline_fraction:.1f}% of calibrated "
                f"roofline (>= {100.0 * stop_roofline_fraction:.0f}%)"
            )
        elif benchmarked_count >= 3 and no_improve_streak >= 2:
            stopped_early = True
            stop_reason = (
                f"marginal improvement < {100.0 * min_improvement:.1f}% "
                "for 2 consecutive candidates"
            )

    trials.extend(rejected_trials)
    if best_entry is None:
        parity_fails = [t for t in trials if t.status == "rejected_parity"]
        if parity_fails:
            reasons = "; ".join(
                f"{t.config}: {t.reason}" for t in parity_fails[:5]
            )
            raise RuntimeError(
                f"autotune: all top_k candidates failed parity verification: {reasons}"
            )
        raise RuntimeError(
            "autotune: all top_k candidates failed during compilation/run"
        )

    best_cfg, best_sched, best_comp, best_prof = best_entry
    speedup = (
        baseline_ms / best_prof.median_ms
        if baseline_ms is not None and best_prof.median_ms > 0
        else None
    )
    result = AutotuneResult(
        best_config=best_cfg,
        best_schedule=best_sched,
        best_compiled=best_comp,
        best_ms=best_prof.median_ms,
        baseline_ms=baseline_ms,
        speedup=speedup,
        best_profile=best_prof,
        device=dev,
        trials=tuple(trials),
        stopped_early=stopped_early,
        stop_reason=stop_reason,
        cache_hit=False,
    )
    if cache_file is not None:
        _save_cached_result(
            cache_file,
            result,
            kernel_fp=kernel_fp,
            space_hash=s_hash,
            eff_target=eff_target,
            dev=dev,
            verify_parity=verify_parity,
            rtol=rtol,
            atol=atol,
        )
    return result
