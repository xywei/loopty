"""Portable device-keyed tile and schedule autotuner for Loopty.

Imports neither ``loopy``, ``islpy``, nor ``pyopencl`` at module import time.
Reuses canonical fingerprinting, JSON cache, and host-array helpers from
:mod:`loopty.perf.autotune` (one-way ``tools -> core``).
"""

from __future__ import annotations

import hashlib
import inspect
import itertools
import json
import os
import platform
import statistics
import sys
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from loopty.perf.autotune import (
    _canonical_json,
    _clone_value,
    _hash_callable_into,
    _hash_schedule_into,
    _json_safe,
    _read_json_file,
    _sha256_short,
    _to_host_ndarray,
    _write_json_atomic,
)
from loopty.perf.tools.launch_trace import _queue_has_profiling

__all__ = [
    "TUNE_CACHE_ENV",
    "TuneCandidate",
    "TuneResult",
    "clear_tune_cache",
    "device_fingerprint",
    "tune",
]

TUNE_CACHE_ENV = "LOOPTY_TUNE_CACHE_DIR"
_CACHE_FORMAT = 1
_CACHE_LOCK = threading.RLock()
_MEMORY_CACHE_MAX = 256
_MEMORY_CACHE: OrderedDict[tuple[str, str], dict[str, Any]] = OrderedDict()

_CL_DEVICE_TYPE_BITS: tuple[tuple[int, str], ...] = (
    (1 << 1, "CPU"),
    (1 << 2, "GPU"),
    (1 << 3, "ACCELERATOR"),
    (1 << 4, "CUSTOM"),
)


def _memory_cache_get(key: tuple[str, str]) -> dict[str, Any] | None:
    with _CACHE_LOCK:
        if (entry := _MEMORY_CACHE.get(key)) is not None:
            _MEMORY_CACHE.move_to_end(key)
        return entry


def _memory_cache_put(key: tuple[str, str], value: dict[str, Any]) -> None:
    with _CACHE_LOCK:
        _MEMORY_CACHE[key] = value
        _MEMORY_CACHE.move_to_end(key)
        while len(_MEMORY_CACHE) > _MEMORY_CACHE_MAX:
            _MEMORY_CACHE.popitem(last=False)


@dataclass(frozen=True)
class TuneCandidate:
    """Evaluation record for one autotuning candidate."""

    params: dict[str, Any]
    median_ms: float | None
    status: str  # "ok", "invalid", "mismatch", "pruned"
    error: str | None = None
    max_abs_err: float | None = None
    predicted_score: float | None = None

    def to_dict(self) -> dict[str, Any]:
        s = self.predicted_score
        score_val = (
            s
            if (isinstance(s, int | float) and s == s and abs(s) != float("inf"))
            else None
        )
        return {
            "params": _json_safe(self.params),
            "median_ms": self.median_ms,
            "status": self.status,
            "error": self.error,
            "max_abs_err": self.max_abs_err,
            "predicted_score": score_val,
        }


@dataclass(frozen=True)
class TuneResult:
    """Result of an autotuning sweep or cache hit."""

    best_params: dict[str, Any]
    best_schedule: Any
    best_ms: float | None
    device_key: str
    entries: tuple[TuneCandidate, ...]
    cache_hit: bool = False
    device_info: dict[str, Any] = field(default_factory=dict)
    problem_key: str | None = None

    def to_markdown(self) -> str:
        best_p = json.dumps(_json_safe(self.best_params), sort_keys=True)
        best_ms_s = f"{self.best_ms:.4f} ms" if self.best_ms is not None else "n/a"
        lines = [
            f"### Loopty Autotune Result (`{self.device_key}`)",
            "",
            f"- **Best params**: `{best_p}`",
            f"- **Best median**: `{best_ms_s}`",
            f"- **Cache hit**: `{self.cache_hit}`",
        ]
        if self.problem_key is not None:
            lines.append(f"- **Problem key**: `{self.problem_key}`")
        lines.extend(
            [
                "",
                "| # | Params | Status | Median (ms) | Max Abs Err | Error |",
                "| ---: | :--- | :--- | ---: | ---: | :--- |",
            ]
        )
        for idx, e in enumerate(self.entries):
            med_s = f"{e.median_ms:.4f}" if e.median_ms is not None else "-"
            err_s = f"{e.max_abs_err:.3e}" if e.max_abs_err is not None else "-"
            msg_s = (e.error or "").replace("|", "\\|").replace("\n", " ")
            p_s = json.dumps(_json_safe(e.params), sort_keys=True)
            lines.append(
                f"| {idx} | `{p_s}` | `{e.status}` | {med_s} | {err_s} | {msg_s} |"
            )
        return "\n".join(lines)

    def to_json(self) -> str:
        return json.dumps(
            {
                "best_params": _json_safe(self.best_params),
                "best_ms": self.best_ms,
                "device_key": self.device_key,
                "device_info": _json_safe(self.device_info),
                "problem_key": self.problem_key,
                "cache_hit": self.cache_hit,
                "entries": [e.to_dict() for e in self.entries],
            },
            indent=2,
            sort_keys=True,
        )


def _format_cl_device_type(raw_type: Any) -> str:
    if isinstance(raw_type, str):
        return raw_type.strip().upper()
    if isinstance(raw_type, int) and not isinstance(raw_type, bool):
        if names := [name for bit, name in _CL_DEVICE_TYPE_BITS if raw_type & bit]:
            return "|".join(names)
        if (cl := sys.modules.get("pyopencl")) is not None:
            try:
                return str(cl.device_type.to_string(raw_type)).strip()
            except Exception:  # noqa: BLE001
                pass
    return str(raw_type)


def _extract_cl_device(queue_or_device: Any) -> Any:
    if queue_or_device is None:
        return None
    if hasattr(queue_or_device, "device"):
        return queue_or_device.device
    if hasattr(queue_or_device, "devices"):
        if queue_or_device.devices:
            return queue_or_device.devices[0]
        raise ValueError("OpenCL Context has no devices")
    if any(
        hasattr(queue_or_device, a)
        for a in ("max_work_group_size", "local_mem_size", "vendor", "name")
    ):
        return queue_or_device
    raise TypeError(
        "device_fingerprint expects None, a pyopencl CommandQueue, Context, or "
        f"Device; got {type(queue_or_device).__name__}"
    )


def device_fingerprint(queue: Any = None) -> dict[str, Any]:
    """Return a deterministic, portable device fingerprint dict with ``key``."""
    if queue is None:
        fields: dict[str, Any] = {
            "backend": "c",
            "machine": platform.machine(),
            "cpu_count": os.cpu_count(),
            "system": platform.system(),
        }
        return {**fields, "key": f"c:{_sha256_short(_canonical_json(fields))}"}
    dev = _extract_cl_device(queue)
    fields = {
        "backend": "opencl",
        "vendor": str(getattr(dev, "vendor", "")).strip(),
        "name": str(getattr(dev, "name", "")).strip(),
        "device_type": _format_cl_device_type(getattr(dev, "type", 0)),
        "max_compute_units": int(getattr(dev, "max_compute_units", 0)),
        "max_work_group_size": int(getattr(dev, "max_work_group_size", 0)),
        "local_mem_size": int(getattr(dev, "local_mem_size", 0)),
        "driver_version": str(getattr(dev, "driver_version", "")).strip(),
    }
    return {**fields, "key": f"opencl:{_sha256_short(_canonical_json(fields))}"}


def _resolve_cache_dir(cache_dir: str | os.PathLike[str] | None) -> Path | None:
    if cache_dir is not None:
        return Path(cache_dir).expanduser()
    env = os.environ.get(TUNE_CACHE_ENV, "").strip()
    return Path(env).expanduser() if env else None


def clear_tune_cache(
    cache_dir: str | os.PathLike[str] | None = None, *, memory_only: bool = False
) -> int:
    """Clear the in-memory tune cache and (optionally) on-disk JSON entries."""
    with _CACHE_LOCK:
        _MEMORY_CACHE.clear()
    if memory_only:
        return 0
    target = _resolve_cache_dir(cache_dir)
    if target is None or not target.is_dir():
        return 0
    removed = 0
    for pattern, count in (("tune_*.json", True), (".tune_*.part", False)):
        for path in target.glob(pattern):
            try:
                path.unlink()
                if count:
                    removed += 1
            except FileNotFoundError:
                pass
    return removed


def _is_schedule_like(obj: Any) -> bool:
    return hasattr(obj, "compiled") and (
        hasattr(obj, "term") or hasattr(obj, "phase_schedules")
    )


@dataclass(frozen=True)
class _CandidateSpec:
    params: dict[str, Any]
    prebuilt: Any = None


def _normalize_candidates(
    candidates: Mapping[str, Sequence[Any]] | Iterable[Any],
) -> list[_CandidateSpec]:
    if isinstance(candidates, Mapping):
        if not candidates:
            raise ValueError("candidates grid must not be empty")
        keys = list(candidates.keys())
        axes: list[list[Any]] = []
        for k in keys:
            vals = candidates[k]
            items = (
                list(vals)
                if (isinstance(vals, Iterable) and not isinstance(vals, str | bytes))
                else [vals]
            )
            if not items:
                raise ValueError(f"candidates axis {k!r} must not be empty")
            axes.append(items)
        return [
            _CandidateSpec(params=dict(zip(keys, combo, strict=True)))
            for combo in itertools.product(*axes)
        ]

    specs: list[_CandidateSpec] = []
    for item in candidates:
        if isinstance(item, Mapping):
            specs.append(_CandidateSpec(params=dict(item)))
        elif isinstance(item, tuple) and len(item) == 2 and _is_schedule_like(item[1]):
            label, sched = item
            specs.append(
                _CandidateSpec(
                    params=dict(label)
                    if isinstance(label, Mapping)
                    else {"label": label},
                    prebuilt=sched,
                )
            )
        else:
            raise TypeError(
                f"each candidate must be a parameter dict or a (label, Schedule) pair, "
                f"got {type(item).__name__}"
            )
    if not specs:
        raise ValueError("candidates must not be empty")
    return specs


def _call_factory(factory: Callable[..., Any], params: Mapping[str, Any]) -> Any:
    try:
        sig = inspect.signature(factory)
    except (TypeError, ValueError):
        return factory(**params)
    pos_or_kw = [
        p
        for p in sig.parameters.values()
        if p.kind
        in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    kw_only = [
        p for p in sig.parameters.values() if p.kind is inspect.Parameter.KEYWORD_ONLY
    ]
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return factory(**params)
    named = {
        p.name for p in pos_or_kw if p.kind is not inspect.Parameter.POSITIONAL_ONLY
    } | {p.name for p in kw_only}
    if params and set(params.keys()).issubset(named):
        return factory(**params)
    if not params and not any(
        p.default is inspect.Parameter.empty for p in (*pos_or_kw, *kw_only)
    ):
        return factory()
    if pos_or_kw and all(
        p.default is not inspect.Parameter.empty for p in pos_or_kw[1:]
    ):
        return factory(dict(params))
    return factory(**params)


def _build_candidate_schedule(
    schedule_factory: Callable[..., Any] | None, spec: _CandidateSpec
) -> Any:
    if spec.prebuilt is not None:
        return spec.prebuilt
    if schedule_factory is None:
        raise TypeError(
            "schedule_factory is required when candidates are parameter dicts"
        )
    sched = _call_factory(schedule_factory, spec.params)
    if not _is_schedule_like(sched):
        raise TypeError(
            f"schedule_factory must return a Schedule or LaunchPlan, "
            f"got {type(sched).__name__}"
        )
    return sched


def _clone_inputs(inputs: Mapping[str, Any], queue: Any) -> dict[str, Any]:
    return {k: _clone_value(v, queue) for k, v in inputs.items()}


def _reset_outputs(
    work_inputs: dict[str, Any],
    orig_inputs: Mapping[str, Any],
    output_names: Iterable[str],
    queue: Any,
) -> None:
    from loopty.backends.compiled import Rows, on_a_device

    for name in output_names:
        if name not in orig_inputs:
            continue
        orig, cur = orig_inputs[name], work_inputs.get(name)
        if isinstance(orig, np.ndarray) and isinstance(cur, np.ndarray):
            np.copyto(cur, orig)
        elif isinstance(orig, Rows) or on_a_device(orig):
            work_inputs[name] = _clone_value(orig, queue)
        else:
            work_inputs[name] = orig


def _to_host_array(val: Any) -> np.ndarray:
    arr = _to_host_ndarray(val)
    return arr.copy() if arr is not None else np.asarray(val).copy()


def _exactness_map_for_schedule(
    sched: Any, output_names: Iterable[str]
) -> dict[str, str]:
    from loopty.backends.executor import exactness_of_output

    sched_obj = getattr(sched, "schedule", sched)
    term = getattr(sched_obj, "term", None)
    if term is None:
        return {}
    out: dict[str, str] = {}
    for name in output_names:
        try:
            out[name] = exactness_of_output(term, sched_obj, name)
        except Exception:  # noqa: BLE001
            pass
    return out


def _compare_outputs(
    got: Mapping[str, np.ndarray],
    ref: Mapping[str, np.ndarray],
    *,
    rtol: float | None = None,
    atol: float | None = None,
    exactness_by_name: Mapping[str, str] | None = None,
) -> tuple[bool, float, str | None]:
    from loopty.perf.tools.inspect_tools import compare_arrays

    if set(got.keys()) != set(ref.keys()):
        return (
            False,
            float("inf"),
            f"output keys mismatch: {sorted(got.keys())} != {sorted(ref.keys())}",
        )
    max_err = 0.0
    for name in sorted(ref.keys()):
        parity = compare_arrays(
            name,
            got[name],
            ref[name],
            exactness=(exactness_by_name or {}).get(name, ""),
            rtol=rtol,
            atol=atol,
        )
        if parity.shape_got != parity.shape_want:
            return (
                False,
                float("inf"),
                f"output {name!r} shape mismatch: "
                f"{parity.shape_got} != {parity.shape_want}",
            )
        max_err = max(max_err, parity.max_abs_err)
        if not parity.ok:
            return (
                False,
                max_err,
                f"output {name!r} failed parity check ({str(parity).strip()})",
            )
    return True, max_err, None


def _infer_problem_key(inputs: Mapping[str, Any]) -> str:
    from loopty.backends.compiled import Rows, on_a_device

    parts: list[Any] = []
    for name in sorted(inputs.keys()):
        val = inputs[name]
        if isinstance(val, Rows):
            parts.append(
                (
                    name,
                    "rows",
                    tuple(int(s) for s in val.values.shape),
                    str(val.values.dtype),
                    tuple(int(s) for s in val.offsets.shape),
                    str(val.offsets.dtype),
                )
            )
        elif isinstance(val, np.ndarray) or on_a_device(val):
            parts.append(
                (name, "arr", tuple(int(s) for s in val.shape), str(val.dtype))
            )
        else:
            parts.append((name, "val", _json_safe(val)))
    return _canonical_json(parts)


def _compute_kernel_digest(
    schedule_factory: Callable[..., Any] | None,
    specs: Sequence[_CandidateSpec],
    explicit_digest: str | None,
) -> str:
    if explicit_digest is not None:
        return explicit_digest
    h = hashlib.sha256()
    if schedule_factory is not None:
        _hash_callable_into(
            h, schedule_factory, include_module=True, include_closures=False
        )
    else:
        for spec in specs:
            h.update(_canonical_json(spec.params).encode("utf-8"))
            if spec.prebuilt is not None:
                _hash_schedule_into(h, spec.prebuilt)
    return h.hexdigest()[:24]


def _make_cache_key(
    kernel_digest: str,
    device_key: str,
    problem_key: str,
    specs: Sequence[_CandidateSpec],
    *,
    top_k: int | None = None,
    use_cost_model: bool = True,
) -> str:
    payload: dict[str, Any] = {
        "v": _CACHE_FORMAT,
        "kernel": kernel_digest,
        "device": device_key,
        "problem": problem_key,
        "candidates": [_json_safe(s.params) for s in specs],
    }
    if top_k is not None:
        payload.update({"top_k": int(top_k), "use_cost_model": bool(use_cost_model)})
    return _sha256_short(_canonical_json(payload), 32)


def _entries_from_cache(raw_entries: Any) -> tuple[TuneCandidate, ...]:
    if not isinstance(raw_entries, list):
        return ()
    return tuple(
        TuneCandidate(
            params=dict(item.get("params", {})),
            median_ms=item.get("median_ms"),
            status=str(item.get("status", "ok")),
            error=item.get("error"),
            max_abs_err=item.get("max_abs_err"),
            predicted_score=item.get("predicted_score"),
        )
        for item in raw_entries
        if isinstance(item, Mapping)
    )


def _check_opencl_wg_limits(sched: Any, queue: Any) -> str | None:
    if queue is None:
        return None
    dev = _extract_cl_device(queue)
    max_wg = getattr(dev, "max_work_group_size", None)
    if not isinstance(max_wg, int) or isinstance(max_wg, bool) or max_wg < 1:
        return None
    max_items = getattr(dev, "max_work_item_sizes", None)

    for sub in sched.phase_schedules if hasattr(sched, "phase_schedules") else (sched,):
        if (knl := getattr(sub, "kernel", None)) is None:
            continue
        try:
            _g, local_dims = knl.default_entrypoint.get_grid_size_upper_bounds_as_exprs(
                knl.callables_table
            )
        except Exception:  # noqa: BLE001
            continue
        if not local_dims:
            continue
        total, all_concrete = 1, True
        for axis, dim in enumerate(local_dims):
            if isinstance(dim, int | np.integer):
                dval = int(dim)
                total *= dval
                if (
                    isinstance(max_items, Sequence)
                    and not isinstance(max_items, str | bytes)
                    and axis < len(max_items)
                    and isinstance(max_items[axis], int)
                    and dval > int(max_items[axis])
                ):
                    return (
                        f"CL_INVALID_WORK_ITEM_SIZE: local axis {axis} size {dval} "
                        f"exceeds device max_work_item_sizes[{axis}] "
                        f"({int(max_items[axis])})"
                    )
            else:
                all_concrete = False
        if all_concrete and total > max_wg:
            return (
                f"CL_INVALID_WORK_GROUP_SIZE: static work-group size {total} "
                f"exceeds device max_work_group_size ({max_wg})"
            )
    return None


def _time_candidate(
    runner: Any,
    sched: Any,
    work_inputs: dict[str, Any],
    orig_inputs: Mapping[str, Any],
    output_names: Sequence[str],
    *,
    queue: Any,
    warmup: int,
    repeat: int,
) -> float:
    is_multiphase = (
        hasattr(sched, "phase_schedules")
        and len(getattr(sched, "phase_schedules", ())) > 1
    )
    use_event_prof = (
        queue is not None and not is_multiphase and _queue_has_profiling(queue)
    )

    for _ in range(max(0, warmup)):
        _reset_outputs(work_inputs, orig_inputs, output_names, queue)
        if queue is not None:
            queue.finish()
        runner(**work_inputs)
        if queue is not None:
            queue.finish()

    samples_ms: list[float] = []
    for _ in range(max(1, repeat)):
        _reset_outputs(work_inputs, orig_inputs, output_names, queue)
        if queue is not None:
            queue.finish()
        t0 = time.perf_counter()
        runner(**work_inputs)
        if use_event_prof and (ev := getattr(runner, "last_event", None)) is not None:
            ev.wait()
            try:
                samples_ms.append(float(ev.profile.end - ev.profile.start) * 1e-6)
                continue
            except Exception:  # noqa: BLE001
                pass
        if queue is not None:
            queue.finish()
        samples_ms.append((time.perf_counter() - t0) * 1e3)
    return float(statistics.median(samples_ms))


def _infer_shape_hints(sched: Any, inputs: Mapping[str, Any]) -> dict[str, int]:
    from loopty.backends.compiled import Rows, on_a_device

    hints = {
        name: int(val)
        for name, val in inputs.items()
        if isinstance(val, int | np.integer) and not isinstance(val, bool)
    }
    term = getattr(getattr(sched, "schedule", sched), "term", None)
    if term is None:
        return hints
    for name, typ in getattr(term, "params", ()):
        if name not in inputs:
            continue
        val = inputs[name]
        if isinstance(val, Rows):
            shape: tuple[int, ...] | None = (int(val.nrows),)
        elif isinstance(val, np.ndarray) or on_a_device(val):
            shape = tuple(int(s) for s in val.shape)
        elif hasattr(val, "shape"):
            try:
                shape = tuple(int(s) for s in val.shape)
            except Exception:  # noqa: BLE001
                shape = None
        else:
            shape = None
        extents = getattr(typ, "extents", None) or getattr(typ, "shape", None)
        if shape is not None and isinstance(extents, tuple):
            for sym, concrete in zip(extents, shape, strict=False):
                if (
                    isinstance(sym_name := getattr(sym, "name", None), str)
                    and sym_name not in hints
                ):
                    hints[sym_name] = int(concrete)
    return hints


def tune(
    schedule_factory: Callable[..., Any] | None,
    inputs: Mapping[str, Any],
    *,
    candidates: Mapping[str, Sequence[Any]] | Iterable[Any],
    queue: Any = None,
    problem_key: str | None = None,
    warmup: int = 1,
    repeat: int = 5,
    verify: bool = True,
    rtol: float | None = None,
    atol: float | None = None,
    cache_dir: str | os.PathLike[str] | None = None,
    use_cache: bool = True,
    use_cost_model: bool = True,
    top_k: int | None = None,
    _kernel_digest: str | None = None,
) -> TuneResult:
    """Autotune a Loopty schedule across ``candidates`` keyed by device fingerprint."""
    if warmup < 0:
        raise ValueError(f"warmup must be non-negative, got {warmup}")
    if repeat < 1:
        raise ValueError(f"repeat must be at least 1, got {repeat}")
    if top_k is not None and top_k < 1:
        raise ValueError(f"top_k must be at least 1, got {top_k}")
    if not isinstance(inputs, Mapping):
        raise TypeError(f"inputs must be a mapping, got {type(inputs).__name__}")

    specs = _normalize_candidates(candidates)
    fp = device_fingerprint(queue)
    device_key = fp["key"]
    resolved_problem = (
        str(problem_key) if problem_key is not None else _infer_problem_key(inputs)
    )
    k_digest = _compute_kernel_digest(schedule_factory, specs, _kernel_digest)
    cache_hash = _make_cache_key(
        k_digest,
        device_key,
        resolved_problem,
        specs,
        top_k=top_k,
        use_cost_model=use_cost_model,
    )
    disk_dir = _resolve_cache_dir(cache_dir)
    cache_scope = str(disk_dir.resolve()) if disk_dir is not None else "__memory__"

    def _match_spec(cached_params: Mapping[str, Any]) -> _CandidateSpec | None:
        target = _canonical_json(cached_params)
        return next((s for s in specs if _canonical_json(s.params) == target), None)

    if use_cache:
        if (mem := _memory_cache_get((cache_scope, cache_hash))) is not None and (
            matched := _match_spec(mem["best_params"])
        ) is not None:
            best_sched = mem.get("_best_schedule") or _build_candidate_schedule(
                schedule_factory, matched
            )
            return TuneResult(
                best_params=dict(matched.params),
                best_schedule=best_sched,
                best_ms=mem.get("best_ms"),
                device_key=device_key,
                entries=_entries_from_cache(mem.get("entries")),
                cache_hit=True,
                device_info=fp,
                problem_key=resolved_problem,
            )
        if disk_dir is not None:
            disk = _read_json_file(disk_dir / f"tune_{cache_hash}.json")
            if (
                disk is not None
                and disk.get("format") == _CACHE_FORMAT
                and isinstance(disk.get("best_params"), Mapping)
            ):
                if (matched := _match_spec(disk["best_params"])) is not None:
                    try:
                        best_sched = _build_candidate_schedule(
                            schedule_factory, matched
                        )
                    except Exception:  # noqa: BLE001
                        best_sched = None
                    if best_sched is not None:
                        _memory_cache_put(
                            (cache_scope, cache_hash),
                            {**disk, "_best_schedule": best_sched},
                        )
                        return TuneResult(
                            best_params=dict(matched.params),
                            best_schedule=best_sched,
                            best_ms=disk.get("best_ms"),
                            device_key=device_key,
                            entries=_entries_from_cache(disk.get("entries")),
                            cache_hit=True,
                            device_info=fp,
                            problem_key=resolved_problem,
                        )

    # Phase 1: construct candidate schedules and catch build/WG errors early.
    built_items: list[tuple[int, dict[str, Any], Any]] = []
    invalid_entries: list[TuneCandidate] = []
    for idx, spec in enumerate(specs):
        p_copy = dict(spec.params)
        try:
            sched = _build_candidate_schedule(schedule_factory, spec)
            if (wg_err := _check_opencl_wg_limits(sched, queue)) is not None:
                invalid_entries.append(
                    TuneCandidate(p_copy, None, "invalid", wg_err, None)
                )
                continue
        except Exception as exc:  # noqa: BLE001
            invalid_entries.append(
                TuneCandidate(
                    p_copy, None, "invalid", f"{type(exc).__name__}: {exc}", None
                )
            )
            continue
        built_items.append((idx, p_copy, sched))

    # Phase 2: static cost-model pre-ranking and optional top_k pruning.
    ordered_items: list[tuple[dict[str, Any], Any, float | None]] = []
    if use_cost_model and built_items:
        from loopty.perf.cost_model import rank_schedules

        by_idx = {idx: (p, s) for idx, p, s in built_items}
        ranked = rank_schedules(
            [(str(idx), s) for idx, _p, s in built_items],
            device=queue,
            shape_hints=_infer_shape_hints(built_items[0][2], inputs),
        )
        for key_str, rep in ranked:
            p_copy, sched = by_idx[int(key_str)]
            pred = (
                float(rep.score)
                if (rep.buildable and abs(rep.score) != float("inf"))
                else None
            )
            ordered_items.append((p_copy, sched, pred))
    else:
        ordered_items = [(p, s, None) for _idx, p, s in built_items]

    pruned_entries: list[TuneCandidate] = []
    if top_k is not None and len(ordered_items) > top_k:
        for p_copy, _sched, pred in ordered_items[top_k:]:
            score_note = f", score={pred:.2f}" if pred is not None else ""
            pruned_entries.append(
                TuneCandidate(
                    p_copy,
                    None,
                    "pruned",
                    f"pruned by static cost model (top_k={top_k}{score_note})",
                    None,
                    pred,
                )
            )
        ordered_items = ordered_items[:top_k]

    # Phase 3: compile, verify, and benchmark selected candidates.
    entries_list: list[TuneCandidate] = []
    valid_results: list[tuple[float, dict[str, Any], Any]] = []
    ref_outputs: dict[str, np.ndarray] | None = None

    for p_copy, sched, pred_score in ordered_items:
        try:
            runner = sched.compiled(queue) if queue is not None else sched.compiled()
            work_inputs = _clone_inputs(inputs, queue)
            if queue is not None:
                queue.finish()
            raw_out = runner(**work_inputs)
            if queue is not None:
                queue.finish()
            output_names = tuple(raw_out.keys()) if isinstance(raw_out, Mapping) else ()
            got_host = (
                {k: _to_host_array(v) for k, v in raw_out.items()}
                if isinstance(raw_out, Mapping)
                else {}
            )
        except Exception as exc:  # noqa: BLE001
            entries_list.append(
                TuneCandidate(
                    p_copy,
                    None,
                    "invalid",
                    f"{type(exc).__name__}: {exc}",
                    None,
                    pred_score,
                )
            )
            continue

        max_abs_err: float | None = None
        if verify:
            if ref_outputs is None:
                ref_outputs, max_abs_err = got_host, 0.0
            else:
                ex_map = (
                    _exactness_map_for_schedule(sched, got_host.keys())
                    if (rtol is None and atol is None)
                    else None
                )
                ok, max_abs_err, err_msg = _compare_outputs(
                    got_host,
                    ref_outputs,
                    rtol=rtol,
                    atol=atol,
                    exactness_by_name=ex_map,
                )
                if not ok:
                    entries_list.append(
                        TuneCandidate(
                            p_copy, None, "mismatch", err_msg, max_abs_err, pred_score
                        )
                    )
                    continue

        try:
            median_ms = _time_candidate(
                runner,
                sched,
                work_inputs,
                inputs,
                output_names,
                queue=queue,
                warmup=warmup,
                repeat=repeat,
            )
        except Exception as exc:  # noqa: BLE001
            entries_list.append(
                TuneCandidate(
                    p_copy,
                    None,
                    "invalid",
                    f"{type(exc).__name__}: {exc}",
                    max_abs_err,
                    pred_score,
                )
            )
            continue

        entries_list.append(
            TuneCandidate(p_copy, median_ms, "ok", None, max_abs_err, pred_score)
        )
        valid_results.append((median_ms, p_copy, sched))

    entries_list.extend(pruned_entries)
    entries_list.extend(invalid_entries)
    if not valid_results:
        reasons = "; ".join(
            f"{e.params} -> {e.status}: {e.error}" for e in entries_list[:5]
        )
        raise RuntimeError(
            f"autotuning found no valid candidate out of {len(entries_list)}: {reasons}"
        )

    valid_results.sort(key=lambda item: item[0])
    best_ms, best_params, best_sched = valid_results[0]
    entries_tuple = tuple(entries_list)

    if use_cache:
        payload: dict[str, Any] = {
            "format": _CACHE_FORMAT,
            "kernel_digest": k_digest,
            "device_key": device_key,
            "device_info": _json_safe(fp),
            "problem_key": resolved_problem,
            "best_params": _json_safe(best_params),
            "best_ms": best_ms,
            "entries": [e.to_dict() for e in entries_tuple],
        }
        _memory_cache_put(
            (cache_scope, cache_hash), {**payload, "_best_schedule": best_sched}
        )
        if disk_dir is not None:
            _write_json_atomic(
                disk_dir / f"tune_{cache_hash}.json", payload, prefix=".tune_"
            )

    return TuneResult(
        best_params=dict(best_params),
        best_schedule=best_sched,
        best_ms=best_ms,
        device_key=device_key,
        entries=entries_tuple,
        cache_hit=False,
        device_info=fp,
        problem_key=resolved_problem,
    )
