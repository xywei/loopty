"""Portable device-keyed tile and schedule autotuner for Loopty.

Provides :func:`tune`, :func:`device_fingerprint`, :func:`clear_tune_cache`,
:class:`TuneCandidate`, and :class:`TuneResult`.

This module imports neither ``loopy``, ``islpy``, nor ``pyopencl`` at module
import time, preserving Loopty's fast lazy startup.
"""

from __future__ import annotations

import functools
import hashlib
import inspect
import itertools
import json
import os
import platform
import statistics
import sys
import tempfile
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "TUNE_CACHE_ENV",
    "TuneCandidate",
    "TuneResult",
    "clear_tune_cache",
    "device_fingerprint",
    "tune",
]

#: Environment variable naming a persistent JSON tune cache directory.
TUNE_CACHE_ENV = "LOOPTY_TUNE_CACHE_DIR"

#: Format version stored inside JSON cache entries.
_CACHE_FORMAT = 1

_CACHE_LOCK = threading.RLock()
#: Maximum number of entries retained in the process-wide in-memory LRU cache.
_MEMORY_CACHE_MAX = 256
#: Bounded LRU in-memory cache: ``(cache_scope, cache_hash) -> dict[str, Any]``.
_MEMORY_CACHE: OrderedDict[tuple[str, str], dict[str, Any]] = OrderedDict()


def _memory_cache_get(key: tuple[str, str]) -> dict[str, Any] | None:
    with _CACHE_LOCK:
        entry = _MEMORY_CACHE.get(key)
        if entry is not None:
            _MEMORY_CACHE.move_to_end(key)
        return entry


def _memory_cache_put(key: tuple[str, str], value: dict[str, Any]) -> None:
    with _CACHE_LOCK:
        _MEMORY_CACHE[key] = value
        _MEMORY_CACHE.move_to_end(key)
        while len(_MEMORY_CACHE) > _MEMORY_CACHE_MAX:
            _MEMORY_CACHE.popitem(last=False)

#: Standard OpenCL CL_DEVICE_TYPE_* bitmask names (avoids importing pyopencl).
_CL_DEVICE_TYPE_BITS: tuple[tuple[int, str], ...] = (
    (1 << 1, "CPU"),
    (1 << 2, "GPU"),
    (1 << 3, "ACCELERATOR"),
    (1 << 4, "CUSTOM"),
)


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
        score_val = (
            self.predicted_score
            if (
                self.predicted_score is not None
                and isinstance(self.predicted_score, int | float)
                and self.predicted_score == self.predicted_score
                and abs(self.predicted_score) != float("inf")
            )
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
        """Render the tuning sweep as a GitHub-flavored Markdown report."""
        best_params_s = json.dumps(_json_safe(self.best_params), sort_keys=True)
        best_ms_s = f"{self.best_ms:.4f} ms" if self.best_ms is not None else "n/a"
        lines = [
            f"### Loopty Autotune Result (`{self.device_key}`)",
            "",
            f"- **Best params**: `{best_params_s}`",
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
        for idx, entry in enumerate(self.entries):
            params_s = json.dumps(_json_safe(entry.params), sort_keys=True)
            med_s = f"{entry.median_ms:.4f}" if entry.median_ms is not None else "-"
            err_s = (
                f"{entry.max_abs_err:.3e}" if entry.max_abs_err is not None else "-"
            )
            msg_s = (entry.error or "").replace("|", "\\|").replace("\n", " ")
            lines.append(
                f"| {idx} | `{params_s}` | `{entry.status}` | "
                f"{med_s} | {err_s} | {msg_s} |"
            )
        return "\n".join(lines)

    def to_json(self) -> str:
        """Serialize tuning metadata and candidate records to JSON."""
        payload = {
            "best_params": _json_safe(self.best_params),
            "best_ms": self.best_ms,
            "device_key": self.device_key,
            "device_info": _json_safe(self.device_info),
            "problem_key": self.problem_key,
            "cache_hit": self.cache_hit,
            "entries": [entry.to_dict() for entry in self.entries],
        }
        return json.dumps(payload, indent=2, sort_keys=True)


def _json_safe(value: Any) -> Any:
    """Convert common Python/NumPy values into JSON-serializable primitives."""
    if value is None or isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, tuple | list):
        return [_json_safe(v) for v in value]
    return repr(value)


def _canonical_json(obj: Any) -> str:
    return json.dumps(_json_safe(obj), sort_keys=True, separators=(",", ":"))


def _sha256_short(text: str, length: int = 16) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:length]


def _format_cl_device_type(raw_type: Any) -> str:
    if isinstance(raw_type, str):
        return raw_type.strip().upper()
    if isinstance(raw_type, int) and not isinstance(raw_type, bool):
        names = [name for bit, name in _CL_DEVICE_TYPE_BITS if raw_type & bit]
        if names:
            return "|".join(names)
        cl = sys.modules.get("pyopencl")
        if cl is not None:
            try:
                return str(cl.device_type.to_string(raw_type)).strip()
            except Exception:  # noqa: BLE001
                pass
        return str(raw_type)
    return str(raw_type)


def _extract_cl_device(queue_or_device: Any) -> Any:
    """Extract an OpenCL device from a CommandQueue, Context, or Device."""
    if queue_or_device is None:
        return None
    if hasattr(queue_or_device, "device"):
        return queue_or_device.device
    if hasattr(queue_or_device, "devices"):
        devices = queue_or_device.devices
        if devices:
            return devices[0]
        raise ValueError("OpenCL Context has no devices")
    # Duck-type a pyopencl.Device (or mock device in tests)
    if any(
        hasattr(queue_or_device, attr)
        for attr in ("max_work_group_size", "local_mem_size", "vendor", "name")
    ):
        return queue_or_device
    raise TypeError(
        "device_fingerprint expects None, a pyopencl CommandQueue, Context, or Device; "
        f"got {type(queue_or_device).__name__}"
    )


def device_fingerprint(queue: Any = None) -> dict[str, Any]:
    """Return a deterministic, portable device fingerprint dict with ``key``.

    * For ``queue=None`` (host C backend): fingerprints
      ``(platform.machine(), os.cpu_count(), platform.system())``.
    * For an OpenCL ``CommandQueue``, ``Context``, or ``Device``: fingerprints
      ``(vendor, name, device_type, max_compute_units, max_work_group_size,
      local_mem_size, driver_version)`` without hardcoding any GPU model.
    """
    if queue is None:
        fields: dict[str, Any] = {
            "backend": "c",
            "machine": platform.machine(),
            "cpu_count": os.cpu_count(),
            "system": platform.system(),
        }
        digest = _sha256_short(_canonical_json(fields))
        return {**fields, "key": f"c:{digest}"}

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
    digest = _sha256_short(_canonical_json(fields))
    return {**fields, "key": f"opencl:{digest}"}


def _resolve_cache_dir(cache_dir: str | os.PathLike[str] | None) -> Path | None:
    if cache_dir is not None:
        return Path(cache_dir).expanduser()
    env = os.environ.get(TUNE_CACHE_ENV, "").strip()
    if env:
        return Path(env).expanduser()
    return None


def clear_tune_cache(
    cache_dir: str | os.PathLike[str] | None = None,
    *,
    memory_only: bool = False,
) -> int:
    """Clear the in-memory tune cache and (optionally) on-disk JSON entries.

    Returns the number of on-disk JSON cache files removed. When
    ``cache_dir`` is ``None`` and ``LOOPTY_TUNE_CACHE_DIR`` is unset, only the
    in-memory cache is cleared and ``0`` is returned.
    """
    with _CACHE_LOCK:
        _MEMORY_CACHE.clear()
    if memory_only:
        return 0
    target = _resolve_cache_dir(cache_dir)
    if target is None or not target.is_dir():
        return 0
    removed = 0
    for path in target.glob("tune_*.json"):
        try:
            path.unlink()
            removed += 1
        except FileNotFoundError:
            pass
    for part in target.glob(".tune_*.part"):
        try:
            part.unlink()
        except FileNotFoundError:
            pass
    return removed


def _is_schedule_like(obj: Any) -> bool:
    """True for Loopty ``Schedule`` or ``LaunchPlan`` instances."""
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
    """Expand a parameter grid, dict sequence, or ``(label, Schedule)`` pairs."""
    if isinstance(candidates, Mapping):
        if not candidates:
            raise ValueError("candidates grid must not be empty")
        keys = list(candidates.keys())
        axes: list[list[Any]] = []
        for k in keys:
            vals = candidates[k]
            if isinstance(vals, Sequence) and not isinstance(vals, str | bytes):
                items = list(vals)
            elif isinstance(vals, Iterable) and not isinstance(vals, str | bytes):
                items = list(vals)
            else:
                items = [vals]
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
        elif (
            isinstance(item, tuple)
            and len(item) == 2
            and _is_schedule_like(item[1])
        ):
            label, sched = item
            params = dict(label) if isinstance(label, Mapping) else {"label": label}
            specs.append(_CandidateSpec(params=params, prebuilt=sched))
        else:
            raise TypeError(
                "each candidate must be a parameter dict or a (label, Schedule) pair, "
                f"got {type(item).__name__}"
            )
    if not specs:
        raise ValueError("candidates must not be empty")
    return specs


def _call_factory(factory: Callable[..., Any], params: Mapping[str, Any]) -> Any:
    """Invoke ``factory`` with ``**params`` or ``(params,)`` based on signature."""
    try:
        sig = inspect.signature(factory)
    except (TypeError, ValueError):
        return factory(**params)

    positional_or_kw: list[inspect.Parameter] = []
    kw_only: list[inspect.Parameter] = []
    has_var_kw = False
    for param in sig.parameters.values():
        if param.kind is inspect.Parameter.VAR_KEYWORD:
            has_var_kw = True
        elif param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            positional_or_kw.append(param)
        elif param.kind is inspect.Parameter.KEYWORD_ONLY:
            kw_only.append(param)

    if has_var_kw:
        return factory(**params)

    named = {
        p.name
        for p in positional_or_kw
        if p.kind is not inspect.Parameter.POSITIONAL_ONLY
    } | {p.name for p in kw_only}
    if params and set(params.keys()).issubset(named):
        return factory(**params)
    if not params and not any(
        p.default is inspect.Parameter.empty for p in (*positional_or_kw, *kw_only)
    ):
        return factory()
    if len(positional_or_kw) >= 1 and all(
        p.default is not inspect.Parameter.empty for p in positional_or_kw[1:]
    ):
        return factory(dict(params))
    return factory(**params)


def _build_candidate_schedule(
    schedule_factory: Callable[..., Any] | None,
    spec: _CandidateSpec,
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


def _clone_value(val: Any, queue: Any) -> Any:
    """Clone an input value without mutating the caller's array."""
    from loopty.compiled import Rows, on_a_device

    if isinstance(val, Rows):
        return Rows(
            _clone_value(val.values, queue),
            offsets=_clone_value(val.offsets, queue),
        )
    if isinstance(val, np.ndarray):
        return val.copy()
    if on_a_device(val):
        q = queue if queue is not None else getattr(val, "queue", None)
        return val.copy(queue=q)
    return val


def _clone_inputs(inputs: Mapping[str, Any], queue: Any) -> dict[str, Any]:
    return {k: _clone_value(v, queue) for k, v in inputs.items()}


def _reset_outputs(
    work_inputs: dict[str, Any],
    orig_inputs: Mapping[str, Any],
    output_names: Iterable[str],
    queue: Any,
) -> None:
    """Reset written output buffers to their initial values before a repetition."""
    from loopty.compiled import Rows, on_a_device

    for name in output_names:
        if name not in orig_inputs:
            continue
        orig = orig_inputs[name]
        cur = work_inputs.get(name)
        if isinstance(orig, np.ndarray) and isinstance(cur, np.ndarray):
            np.copyto(cur, orig)
        elif isinstance(orig, Rows):
            work_inputs[name] = _clone_value(orig, queue)
        elif on_a_device(orig):
            work_inputs[name] = _clone_value(orig, queue)
        else:
            work_inputs[name] = orig


def _to_host_array(val: Any) -> np.ndarray:
    from loopty.compiled import Rows, on_a_device

    if isinstance(val, Rows):
        return _to_host_array(val.values)
    if on_a_device(val):
        return np.asarray(val.get())
    return np.asarray(val).copy()


def _exactness_map_for_schedule(
    sched: Any, output_names: Iterable[str]
) -> dict[str, str]:
    """Resolve ``tolerance.py`` exactness classes for ``output_names`` on ``sched``."""
    from loopty.executor import exactness_of_output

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
    """Compare candidate outputs with :func:`loopty.tools.inspect_tools.compare_arrays`.

    When ``rtol`` and ``atol`` are both ``None``, applies the per-output
    exactness classes from :mod:`loopty.tolerance`.
    """
    from loopty.tools.inspect_tools import compare_arrays

    if set(got.keys()) != set(ref.keys()):
        return (
            False,
            float("inf"),
            f"output keys mismatch: {sorted(got.keys())} != {sorted(ref.keys())}",
        )
    max_err = 0.0
    for name in sorted(ref.keys()):
        ex = (exactness_by_name or {}).get(name, "")
        parity = compare_arrays(
            name,
            got[name],
            ref[name],
            exactness=ex,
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
        if parity.max_abs_err > max_err:
            max_err = parity.max_abs_err
        if not parity.ok:
            return (
                False,
                max_err,
                f"output {name!r} failed parity check ({str(parity).strip()})",
            )
    return True, max_err, None


def _queue_has_profiling(queue: Any) -> bool:
    if queue is None:
        return False
    cl = sys.modules.get("pyopencl")
    if cl is None:
        return False
    try:
        props = getattr(queue, "properties", 0)
        return bool(props & cl.command_queue_properties.PROFILING_ENABLE)
    except Exception:  # noqa: BLE001
        return False


def _infer_problem_key(inputs: Mapping[str, Any]) -> str:
    from loopty.compiled import Rows, on_a_device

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
                (
                    name,
                    "arr",
                    tuple(int(s) for s in val.shape),
                    str(val.dtype),
                )
            )
        else:
            parts.append((name, "val", _json_safe(val)))
    return _canonical_json(parts)


def _hash_schedule_into(h: Any, sched_like: Any) -> None:
    sched = getattr(sched_like, "schedule", sched_like)
    term = getattr(sched, "term", None)
    if term is not None:
        try:
            from loopty.build_cache import digest as term_digest

            d = term_digest(term)
            if d is not None:
                h.update(d.encode("utf-8"))
        except Exception:  # noqa: BLE001
            h.update(repr(term.name).encode("utf-8"))
    h.update(str(getattr(sched, "target", "")).encode("utf-8"))
    h.update(repr(getattr(sched, "_steps", ())).encode("utf-8"))


def _compute_kernel_digest(
    schedule_factory: Callable[..., Any] | None,
    specs: Sequence[_CandidateSpec],
    explicit_digest: str | None,
) -> str:
    if explicit_digest is not None:
        return explicit_digest
    h = hashlib.sha256()
    if schedule_factory is not None:
        fn: Any = schedule_factory
        bound_args: tuple[Any, ...] = ()
        bound_kw: dict[str, Any] = {}
        while isinstance(fn, functools.partial):
            bound_args = fn.args + bound_args
            bound_kw = {**fn.keywords, **bound_kw}
            fn = fn.func
        unwrapped = inspect.unwrap(fn)
        h.update(str(getattr(unwrapped, "__module__", "")).encode("utf-8"))
        h.update(b"|")
        h.update(str(getattr(unwrapped, "__qualname__", "")).encode("utf-8"))
        code = getattr(unwrapped, "__code__", None)
        if code is not None:
            h.update(b"|")
            h.update(code.co_code)
            h.update(b"|")
            h.update(_canonical_json(code.co_varnames).encode("utf-8"))
        for arg in bound_args:
            h.update(b"|")
            if _is_schedule_like(arg):
                _hash_schedule_into(h, arg)
            else:
                h.update(_canonical_json(arg).encode("utf-8"))
        for k, v in sorted(bound_kw.items()):
            h.update(b"|")
            h.update(k.encode("utf-8"))
            h.update(b"=")
            if _is_schedule_like(v):
                _hash_schedule_into(h, v)
            else:
                h.update(_canonical_json(v).encode("utf-8"))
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
        payload["top_k"] = int(top_k)
        payload["use_cost_model"] = bool(use_cost_model)
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()[:32]


def _read_disk_cache(cache_dir: Path, cache_hash: str) -> dict[str, Any] | None:
    path = cache_dir / f"tune_{cache_hash}.json"
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None
    if not isinstance(data, dict) or data.get("format") != _CACHE_FORMAT:
        return None
    return data


def _write_disk_cache(
    cache_dir: Path, cache_hash: str, payload: dict[str, Any]
) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    final_path = cache_dir / f"tune_{cache_hash}.json"
    text = json.dumps(payload, indent=2, sort_keys=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=".tune_", suffix=".part", dir=str(cache_dir)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp_name, final_path)
    except Exception:  # noqa: BLE001
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _match_cached_spec(
    specs: Sequence[_CandidateSpec],
    cached_params: Mapping[str, Any],
) -> _CandidateSpec | None:
    target = _canonical_json(cached_params)
    for spec in specs:
        if _canonical_json(spec.params) == target:
            return spec
    return None


def _entries_from_cache(raw_entries: Any) -> tuple[TuneCandidate, ...]:
    if not isinstance(raw_entries, list):
        return ()
    out: list[TuneCandidate] = []
    for item in raw_entries:
        if not isinstance(item, Mapping):
            continue
        out.append(
            TuneCandidate(
                params=dict(item.get("params", {})),
                median_ms=item.get("median_ms"),
                status=str(item.get("status", "ok")),
                error=item.get("error"),
                max_abs_err=item.get("max_abs_err"),
                predicted_score=item.get("predicted_score"),
            )
        )
    return tuple(out)


def _check_opencl_wg_limits(sched: Any, queue: Any) -> str | None:
    """Return an error message if ``sched`` exceeds ``queue``'s static WG limits."""
    if queue is None:
        return None
    dev = _extract_cl_device(queue)
    max_wg = getattr(dev, "max_work_group_size", None)
    if not isinstance(max_wg, int) or isinstance(max_wg, bool) or max_wg < 1:
        return None
    max_items = getattr(dev, "max_work_item_sizes", None)

    sub_scheds = (
        sched.phase_schedules
        if hasattr(sched, "phase_schedules")
        else (sched,)
    )
    for sub in sub_scheds:
        knl = getattr(sub, "kernel", None)
        if knl is None:
            continue
        try:
            entry = knl.default_entrypoint
            _g, local_dims = entry.get_grid_size_upper_bounds_as_exprs(
                knl.callables_table
            )
        except Exception:  # noqa: BLE001
            continue
        if not local_dims:
            continue
        total = 1
        all_concrete = True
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
    """Warm up and benchmark a compiled candidate, returning median milliseconds."""
    is_multiphase = hasattr(sched, "phase_schedules") and (
        len(getattr(sched, "phase_schedules", ())) > 1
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
        if use_event_prof and getattr(runner, "last_event", None) is not None:
            ev = runner.last_event
            ev.wait()
            try:
                dt_ms = float(ev.profile.end - ev.profile.start) * 1e-6
                samples_ms.append(dt_ms)
                continue
            except Exception:  # noqa: BLE001
                pass
        if queue is not None:
            queue.finish()
        dt_ms = (time.perf_counter() - t0) * 1e3
        samples_ms.append(dt_ms)

    return float(statistics.median(samples_ms))


def _infer_shape_hints(
    sched: Any, inputs: Mapping[str, Any]
) -> dict[str, int]:
    """Infer symbolic dimension hints from ``inputs`` and ``sched.term``."""
    from loopty.compiled import Rows, on_a_device

    hints: dict[str, int] = {}
    for name, val in inputs.items():
        if isinstance(val, int | np.integer) and not isinstance(val, bool):
            hints[name] = int(val)

    term = getattr(getattr(sched, "schedule", sched), "term", None)
    if term is None:
        return hints
    for name, typ in getattr(term, "params", ()):
        if name not in inputs:
            continue
        val = inputs[name]
        shape: tuple[int, ...] | None = None
        if isinstance(val, Rows):
            shape = (int(val.nrows),)
        elif isinstance(val, np.ndarray) or on_a_device(val):
            shape = tuple(int(s) for s in val.shape)
        elif hasattr(val, "shape"):
            try:
                shape = tuple(int(s) for s in val.shape)
            except Exception:  # noqa: BLE001
                shape = None
        if shape is None:
            continue
        extents = getattr(typ, "extents", None) or getattr(typ, "shape", None)
        if not isinstance(extents, tuple):
            continue
        for sym, concrete in zip(extents, shape, strict=False):
            sym_name = getattr(sym, "name", None)
            if isinstance(sym_name, str) and sym_name not in hints:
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
    """Autotune a Loopty schedule across ``candidates`` keyed by device fingerprint.

    Parameters
    ----------
    schedule_factory:
        Callable mapping candidate parameters (as ``**params`` or a single
        ``params`` dict) to a :class:`~loopty.schedule.Schedule` or
        :class:`~loopty.launches.LaunchPlan`. May be ``None`` when
        ``candidates`` are ``(label, Schedule)`` pairs.
    inputs:
        Mapping of kernel argument names to NumPy or PyOpenCL arrays (and
        scalars / :class:`~loopty.compiled.Rows`). Never mutated in place.
    candidates:
        Either a ``dict[str, Sequence[Any]]`` parameter grid (expanded by
        Cartesian product), an iterable of parameter dicts, or an iterable of
        ``(label, Schedule)`` pairs.
    queue:
        ``None`` for host C execution, or a ``pyopencl.CommandQueue`` for
        OpenCL execution.
    problem_key:
        Optional problem size/shape key for caching. When ``None``, inferred
        deterministically from ``inputs`` shapes and dtypes.
    warmup:
        Number of untimed warm-up launches per valid candidate (default ``1``).
    repeat:
        Number of timed launches per valid candidate; median is reported
        (default ``5``).
    verify:
        When ``True`` (default), verifies every valid candidate's outputs
        against the first valid candidate within ``(rtol, atol)`` and rejects
        mismatches with ``status="mismatch"``.
    cache_dir:
        Optional directory for persistent JSON caching. Falls back to the
        ``LOOPTY_TUNE_CACHE_DIR`` environment variable; when neither is set,
        uses an in-memory cache only.
    use_cache:
        When ``True`` (default), checks and updates the tune cache.
    use_cost_model:
        When ``True`` (default), statically pre-ranks buildable candidates with
        :func:`~loopty.cost_model.rank_schedules` before compiling and
        benchmarking them.
    top_k:
        Optional cap on the number of top-ranked buildable candidates to
        compile and benchmark. Remaining candidates are recorded with
        ``status="pruned"`` without spending device compile/execution time.
    """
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

    if use_cache:
        mem_entry = _memory_cache_get((cache_scope, cache_hash))
        if mem_entry is not None:
            matched = _match_cached_spec(specs, mem_entry["best_params"])
            if matched is not None:
                best_sched = mem_entry.get("_best_schedule")
                if best_sched is None:
                    best_sched = _build_candidate_schedule(schedule_factory, matched)
                return TuneResult(
                    best_params=dict(matched.params),
                    best_schedule=best_sched,
                    best_ms=mem_entry.get("best_ms"),
                    device_key=device_key,
                    entries=_entries_from_cache(mem_entry.get("entries")),
                    cache_hit=True,
                    device_info=fp,
                    problem_key=resolved_problem,
                )

        if disk_dir is not None:
            disk_entry = _read_disk_cache(disk_dir, cache_hash)
            if disk_entry is not None and isinstance(
                disk_entry.get("best_params"), Mapping
            ):
                matched = _match_cached_spec(specs, disk_entry["best_params"])
                if matched is not None:
                    try:
                        best_sched = _build_candidate_schedule(
                            schedule_factory, matched
                        )
                    except Exception:  # noqa: BLE001
                        best_sched = None
                    if best_sched is not None:
                        entries = _entries_from_cache(disk_entry.get("entries"))
                        _memory_cache_put(
                            (cache_scope, cache_hash),
                            {
                                **disk_entry,
                                "_best_schedule": best_sched,
                            },
                        )
                        return TuneResult(
                            best_params=dict(matched.params),
                            best_schedule=best_sched,
                            best_ms=disk_entry.get("best_ms"),
                            device_key=device_key,
                            entries=entries,
                            cache_hit=True,
                            device_info=fp,
                            problem_key=resolved_problem,
                        )

    # Cache miss (or use_cache=False): build, statically pre-rank, and benchmark.
    entries_list: list[TuneCandidate] = []
    valid_results: list[tuple[float, dict[str, Any], Any]] = []
    ref_outputs: dict[str, np.ndarray] | None = None

    # Phase 1: construct candidate schedules and catch build/WG errors early.
    built_items: list[tuple[int, dict[str, Any], Any]] = []
    invalid_entries: list[TuneCandidate] = []
    for idx, spec in enumerate(specs):
        params_copy = dict(spec.params)
        try:
            sched = _build_candidate_schedule(schedule_factory, spec)
            wg_err = _check_opencl_wg_limits(sched, queue)
            if wg_err is not None:
                invalid_entries.append(
                    TuneCandidate(
                        params=params_copy,
                        median_ms=None,
                        status="invalid",
                        error=wg_err,
                        max_abs_err=None,
                    )
                )
                continue
        except Exception as exc:  # noqa: BLE001
            invalid_entries.append(
                TuneCandidate(
                    params=params_copy,
                    median_ms=None,
                    status="invalid",
                    error=f"{type(exc).__name__}: {exc}",
                    max_abs_err=None,
                )
            )
            continue
        built_items.append((idx, params_copy, sched))

    # Phase 2: static cost-model pre-ranking (and optional top_k pruning).
    ordered_items: list[tuple[dict[str, Any], Any, float | None]] = []
    if use_cost_model and built_items:
        from loopty.cost_model import rank_schedules

        shape_hints = _infer_shape_hints(built_items[0][2], inputs)
        by_idx = {idx: (params_copy, sched) for idx, params_copy, sched in built_items}
        ranked = rank_schedules(
            [(str(idx), sched) for idx, _p, sched in built_items],
            device=queue,
            shape_hints=shape_hints,
        )
        for key_str, report in ranked:
            params_copy, sched = by_idx[int(key_str)]
            pred = (
                float(report.score)
                if (report.buildable and abs(report.score) != float("inf"))
                else None
            )
            ordered_items.append((params_copy, sched, pred))
    else:
        ordered_items = [
            (params_copy, sched, None) for _idx, params_copy, sched in built_items
        ]

    pruned_entries: list[TuneCandidate] = []
    if top_k is not None and len(ordered_items) > top_k:
        for params_copy, _sched, pred in ordered_items[top_k:]:
            score_note = f", score={pred:.2f}" if pred is not None else ""
            pruned_entries.append(
                TuneCandidate(
                    params=params_copy,
                    median_ms=None,
                    status="pruned",
                    error=f"pruned by static cost model (top_k={top_k}{score_note})",
                    max_abs_err=None,
                    predicted_score=pred,
                )
            )
        ordered_items = ordered_items[:top_k]

    # Phase 3: compile, verify, and benchmark selected candidates.
    for params_copy, sched, pred_score in ordered_items:
        try:
            runner = sched.compiled(queue) if queue is not None else sched.compiled()
            work_inputs = _clone_inputs(inputs, queue)
            if queue is not None:
                queue.finish()
            raw_out = runner(**work_inputs)
            if queue is not None:
                queue.finish()
            output_names = (
                tuple(raw_out.keys()) if isinstance(raw_out, Mapping) else ()
            )
            got_host = (
                {k: _to_host_array(v) for k, v in raw_out.items()}
                if isinstance(raw_out, Mapping)
                else {}
            )
        except Exception as exc:  # noqa: BLE001
            entries_list.append(
                TuneCandidate(
                    params=params_copy,
                    median_ms=None,
                    status="invalid",
                    error=f"{type(exc).__name__}: {exc}",
                    max_abs_err=None,
                    predicted_score=pred_score,
                )
            )
            continue

        max_abs_err: float | None = None
        if verify:
            if ref_outputs is None:
                ref_outputs = got_host
                max_abs_err = 0.0
            else:
                ex_map = (
                    _exactness_map_for_schedule(sched, got_host.keys())
                    if rtol is None and atol is None
                    else None
                )
                ok, err_val, err_msg = _compare_outputs(
                    got_host,
                    ref_outputs,
                    rtol=rtol,
                    atol=atol,
                    exactness_by_name=ex_map,
                )
                max_abs_err = err_val
                if not ok:
                    entries_list.append(
                        TuneCandidate(
                            params=params_copy,
                            median_ms=None,
                            status="mismatch",
                            error=err_msg,
                            max_abs_err=max_abs_err,
                            predicted_score=pred_score,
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
                    params=params_copy,
                    median_ms=None,
                    status="invalid",
                    error=f"{type(exc).__name__}: {exc}",
                    max_abs_err=max_abs_err,
                    predicted_score=pred_score,
                )
            )
            continue

        entries_list.append(
            TuneCandidate(
                params=params_copy,
                median_ms=median_ms,
                status="ok",
                error=None,
                max_abs_err=max_abs_err,
                predicted_score=pred_score,
            )
        )
        valid_results.append((median_ms, params_copy, sched))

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
        cache_payload: dict[str, Any] = {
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
            (cache_scope, cache_hash),
            {
                **cache_payload,
                "_best_schedule": best_sched,
            },
        )
        if disk_dir is not None:
            _write_disk_cache(disk_dir, cache_hash, cache_payload)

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
