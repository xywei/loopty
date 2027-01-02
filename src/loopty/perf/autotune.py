"""Verified cost-guided schedule autotuner.

Sits in core :mod:`loopty` with zero top-level imports of ``loopy``, ``islpy``,
``pyopencl``, or ``loopty.perf.tools``.
"""

from __future__ import annotations

import functools
import hashlib
import inspect
import itertools
import json
import math
import os
import re
import socket
import tempfile
import time
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from loopty.perf.profiler import (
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


# {{{ Shared neutral JSON, fingerprinting, atomic cache & host-array helpers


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


def _sha256_short(text: str, length: int = 16) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:length]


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
    return _ABS_WIN_PATH_RE.sub("<path>", out)


def _term_fingerprint(term: Any) -> str:
    """Path-independent SHA-256 fingerprint of a Loopty ``Term``."""
    try:
        from loopty.backends.build_cache import digest as term_digest

        if (d := term_digest(term)) is not None:
            return _sha256_short(str(d), 24)
    except Exception:  # noqa: BLE001
        pass
    h = hashlib.sha256()
    h.update(f"{getattr(term, 'name', '')}|{getattr(term, 'sizes', ())!r}".encode())
    for pname, ptype in getattr(term, "params", ()):
        h.update(f"|{pname}:{ptype!r}".encode())
    for stmt in getattr(term, "stmts", ()):
        h.update(
            f"|{getattr(stmt, 'id', '')}{getattr(stmt, 'inames', ())!r}"
            f"{getattr(stmt, 'assignee', '')!r}{getattr(stmt, 'expr', '')!r}"
            f"{getattr(stmt, 'kind', '')}".encode()
        )
    return h.hexdigest()[:24]


def _hash_schedule_into(h: Any, sched_like: Any) -> None:
    sched = getattr(sched_like, "schedule", sched_like)
    if (term := getattr(sched, "term", None)) is not None:
        h.update(_term_fingerprint(term).encode("utf-8"))
    h.update(str(getattr(sched, "target", "")).encode("utf-8"))
    h.update(repr(getattr(sched, "_steps", ())).encode("utf-8"))


def _hash_callable_into(
    h: Any,
    fn: Any,
    *,
    include_module: bool = False,
    include_closures: bool = True,
) -> None:
    """Hash a callable (unwrapping ``partial`` & wrappers) into SHA-256 ``h``."""
    bound_args: tuple[Any, ...] = ()
    bound_kw: dict[str, Any] = {}
    while isinstance(fn, functools.partial):
        bound_args = fn.args + bound_args
        bound_kw = {**fn.keywords, **bound_kw}
        fn = fn.func

    unwrapped = inspect.unwrap(fn) if callable(fn) else fn
    if include_module:
        h.update(f"{getattr(unwrapped, '__module__', '')}|".encode())
    h.update(str(getattr(unwrapped, "__qualname__", type(unwrapped).__name__)).encode())
    if (code := getattr(unwrapped, "__code__", None)) is not None:
        h.update(b"|")
        h.update(code.co_code)
        h.update(b"|" + _canonical_json(code.co_names).encode())
        h.update(b"|" + _canonical_json(code.co_varnames).encode())
        safe_consts = [
            c
            for c in code.co_consts
            if c is None or isinstance(c, bool | int | float | str | bytes | tuple)
        ]
        h.update(b"|" + _canonical_json(safe_consts).encode())

    if include_closures:
        try:
            cvars = inspect.getclosurevars(unwrapped)
            for mapping in (cvars.nonlocals, cvars.globals):
                for k in sorted(mapping):
                    v = mapping[k]
                    if getattr(v, "term", None) is not None:
                        h.update(f"|{k}=term:{_term_fingerprint(v.term)}".encode())
                    elif isinstance(v, bool | int | float | str):
                        h.update(f"|{k}={_canonical_json(v)}".encode())
        except Exception:  # noqa: BLE001
            pass

    def _hash_val(prefix: bytes, val: Any) -> None:
        h.update(prefix)
        if getattr(val, "term", None) is not None and hasattr(val, "compiled"):
            _hash_schedule_into(h, val)
        elif getattr(val, "term", None) is not None:
            h.update(f"term:{_term_fingerprint(val.term)}".encode())
        else:
            h.update(_canonical_json(val).encode("utf-8"))

    for arg in bound_args:
        _hash_val(b"|arg=", arg)
    for k in sorted(bound_kw):
        _hash_val(f"|kw:{k}=".encode(), bound_kw[k])


def _read_json_file(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:  # noqa: BLE001
        return None


def _write_json_atomic(
    path: Path, payload: Mapping[str, Any], *, prefix: str = ".tmp_"
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=prefix, suffix=".part", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp_name, path)
    except Exception:  # noqa: BLE001
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _clone_value(val: Any, queue: Any = None) -> Any:
    """Create an isolated copy of a host, Arr, Rows, or device array value."""
    from loopty.ir.arr import Arr

    if isinstance(val, Arr | np.ndarray):
        return val.copy()
    if callable(getattr(val, "clone", None)):
        return val.clone()
    if hasattr(val, "values") and hasattr(val, "offsets"):
        return type(val)(
            _clone_value(val.values, queue), offsets=_clone_value(val.offsets, queue)
        )
    if callable(getattr(val, "copy", None)):
        q = queue if queue is not None else getattr(val, "queue", None)
        if q is not None:
            try:
                return val.copy(queue=q)
            except TypeError:
                pass
        return val.copy()
    return val


def _copy_inputs_for_parity(
    inputs: Mapping[str, Any], *, queue: Any = None
) -> dict[str, Any]:
    return {k: _clone_value(v, queue) for k, v in inputs.items()}


def _to_host_ndarray(val: Any) -> np.ndarray | None:
    """Convert an array-like kernel argument or output to a host ``np.ndarray``."""
    if isinstance(val, np.ndarray):
        return val
    if hasattr(val, "cells") and getattr(val, "domain", None) is not None:
        return np.asarray(val.cells())
    if hasattr(val, "detach") and hasattr(val, "cpu"):
        return np.asarray(val.detach().cpu().numpy())
    if callable(getattr(val, "numpy", None)):
        return np.asarray(val.numpy())
    if hasattr(val, "values") and hasattr(val, "offsets"):
        return _to_host_ndarray(val.values)
    if callable(getattr(val, "get", None)):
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


# }}}


# {{{ Search space & result dataclasses


@dataclass(frozen=True)
class AutotuneSpace:
    """Discrete Cartesian search space of schedule parameters."""

    params: dict[str, tuple[Any, ...]] = field(default_factory=dict)

    def __init__(
        self, params: Mapping[str, Sequence[Any]] | None = None, **kwargs: Sequence[Any]
    ) -> None:
        merged = {
            **(
                {str(k): tuple(v) for k, v in params.items()}
                if params is not None
                else {}
            ),
            **{str(k): tuple(v) for k, v in kwargs.items()},
        }
        for k, tup in merged.items():
            if not tup:
                raise ValueError(f"AutotuneSpace axis {k!r} must be non-empty")
        object.__setattr__(self, "params", merged)

    def __len__(self) -> int:
        return math.prod(len(v) for v in self.params.values()) if self.params else 1

    def candidates(self, max_candidates: int | None = None) -> list[dict[str, Any]]:
        if not self.params:
            return [{}]
        keys = list(self.params.keys())
        combos = itertools.product(*(self.params[k] for k in keys))
        if max_candidates is not None:
            combos = itertools.islice(combos, max_candidates)
        return [dict(zip(keys, combo, strict=True)) for combo in combos]


@dataclass(frozen=True)
class AutotuneTrial:
    """Audit record for a single candidate configuration."""

    config: dict[str, Any]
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
            f"**{self.n_pruned}** statically pruned, **{self.n_rejected}** rejected",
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
                f"| {idx} | `{tr.config}` | {tr.status} | "
                f"{sc_s} | {ms_s} | {reason_s} |"
            )
        return "\n".join(lines)


# }}}


# {{{ Builder, static ranking & parity gate


def _default_kernel_builder(
    kernel_obj: Any, target: str
) -> Callable[[dict[str, Any]], Any]:
    from loopty.schedule import Schedule

    last_stmt = kernel_obj.term.stmts[-1]
    out_name = last_stmt.assignee.array
    out_inames = tuple(last_stmt.inames)

    def _build(cfg: dict[str, Any]) -> Any:
        sched = Schedule(kernel_obj, target=target)
        out_handle = getattr(kernel_obj, out_name)
        split_axes: list[str] = []
        for axis in out_inames:
            if (factor := cfg.get(f"tile_{axis}")) is not None and int(factor) > 1:
                sched = sched.split(getattr(out_handle, axis), int(factor))
                split_axes.append(axis)
        if (
            cfg.get("tile") is not None
            and int(cfg["tile"]) > 1
            and out_inames
            and out_inames[0] not in split_axes
        ):
            sched = sched.split(getattr(out_handle, out_inames[0]), int(cfg["tile"]))
            split_axes.append(out_inames[0])

        if (
            target == "c"
            and cfg.get("parallel")
            and (
                par_ax := cfg.get("parallel_axis")
                or (out_inames[0] if out_inames else None)
            )
        ):
            h = getattr(out_handle, par_ax)
            sched = sched.parallel(h.outer if par_ax in split_axes else h)
        if (
            target == "c"
            and (cfg.get("vectorize") or cfg.get("simd"))
            and (
                vec_ax := cfg.get("simd_axis")
                or (out_inames[-1] if out_inames else None)
            )
        ):
            h = getattr(out_handle, vec_ax)
            sched = sched.simd(h.inner if vec_ax in split_axes else h)
        if (unroll := cfg.get("unroll")) and out_inames:
            unr_ax = cfg.get("unroll_axis") or out_inames[-1]
            h = getattr(out_handle, unr_ax)
            loop = h.inner if unr_ax in split_axes else h
            if isinstance(unroll, bool):
                if unr_ax in split_axes:
                    sched = sched.tag({loop: "unr"})
            elif isinstance(unroll, int) and unroll > 1:
                if unr_ax not in split_axes:
                    sched = sched.split(h, int(unroll))
                    loop = h.inner
                sched = sched.tag({loop: "unr"})
        if (split_k := cfg.get("split_k")) is not None and int(split_k) > 1:
            if red_axes := list(getattr(out_handle, "_reduction_inames", ())):
                sched = sched.split_reduce(
                    getattr(out_handle, red_axes[0]), parts=int(split_k)
                )
        if target == "c" and cfg.get("host_isa", True):
            sched = sched.with_host_isa()
        return sched

    return _build


def _of_the_baseline(
    builder: Callable[[dict[str, Any]], Any], baseline: Any
) -> Callable[[dict[str, Any]], Any]:
    """``builder``, refused where what would run is another kernel than ``baseline``.

    A builder may return a launch plan next to its schedule. The plan is what gets
    compiled, so both are compared.
    """
    from loopty.schedule import IllegalCast
    from loopty.schedule.guards import _same_kernel_family

    def scheduled(item: Any) -> Any:
        return item if hasattr(item, "term") else getattr(item, "schedule", item)

    def name_of(item: Any) -> str:
        return getattr(getattr(item, "term", None), "name", type(item).__name__)

    base = scheduled(baseline)
    source = getattr(base, "_first_source", None)

    def _build(cfg: dict[str, Any]) -> Any:
        built = builder(cfg)
        pair = built if isinstance(built, tuple) and len(built) == 2 else (built, None)
        for sched in (scheduled(item) for item in pair if item is not None):
            if source is not None and getattr(sched, "_first_source", None) is source:
                continue
            if _same_kernel_family(base, sched):
                continue
            raise IllegalCast(
                f"{cfg} would run {name_of(sched)}, which could not be shown to be "
                f"the kernel of the baseline, {name_of(base)}",
                fix="Build every candidate from the baseline's kernel, or pass "
                "verify_parity=True to accept another kernel that computes the "
                "same outputs on these inputs.",
            )
        return built

    return _build


def _static_rank_score(
    sched: Any, target: str, *, flops: float | None = None
) -> tuple[bool, float, str]:
    from loopty.perf.cost_model import PerformanceWarning, analyze_schedule

    ok_build, build_reason = sched.buildable
    if not ok_build:
        return False, -1e9, build_reason
    if refused := [
        f
        for f in sched.facts()
        if f.status.value == "refuted" and f.kind != "derivation"
    ]:
        return False, -1e9, f"refuted obligation: {refused[0].kind}"

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PerformanceWarning)
        rep = analyze_schedule(sched)
    if not rep.buildable:
        return False, -1e9, rep.error or "cost model marked unbuildable"

    score = float(rep.score)
    if target == "c":
        score += 5.0 * float(rep.vectorized_loops) - 2.0 * float(
            rep.unvectorized_reductions
        )
        history = " ".join(str(step) for step in getattr(sched, "history", ()))
        has_omp = "parallel(" in history
        has_simd = "simd(" in history
        has_unr = False
        if (code := getattr(sched, "_code", None)) is not None:
            for iname_obj in code.default_entrypoint.inames.values():
                for tag in iname_obj.tags:
                    tlow = type(tag).__name__.lower()
                    if "hostthreads" in tlow or (
                        "openmp" in tlow and "simd" not in tlow
                    ):
                        has_omp = True
                    elif "simd" in tlow or "vectorize" in tlow:
                        has_simd = True
                    elif "unroll" in tlow:
                        has_unr = True
        if has_omp:
            score += 8.0 if (flops is None or flops >= 2.0e7) else -2.0
        if has_simd:
            score += 12.0
        if has_unr:
            score += 2.0
        for tok, bonus in (
            ("with_host_isa", 3.0),
            ("expand_reduction", 12.0),
            ("split(", 2.0),
        ):
            if tok in history:
                score += bonus
    return True, score, ""


def _compile_runnable(runnable: Any, *, target: str, queue: Any) -> Any:
    return runnable.compiled(queue) if target == "opencl" else runnable.compiled()


def _extract_host_outputs(
    run_inputs: Mapping[str, Any], ret: Any
) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for src in (run_inputs, ret if isinstance(ret, Mapping) else {}):
        for k, v in src.items():
            if (arr := _to_host_ndarray(v)) is not None:
                out[str(k)] = arr.copy()
    return out


def _can_run_native_fast(
    kernel_obj: Any, inputs: Mapping[str, Any], *, flops: float | None
) -> bool:
    if not callable(kernel_obj) or (flops is not None and flops > 50_000):
        return False
    from loopty.ir.arr import Arr

    term = getattr(kernel_obj, "term", None)
    has_red = (
        any(
            "Reduction(" in repr(getattr(s, "expr", ""))
            for s in getattr(term, "stmts", ())
        )
        if term
        else False
    )
    limit = 256 if has_red else 2048
    for v in inputs.values():
        if isinstance(v, Arr):
            arr = _to_host_ndarray(v)
            if arr is None or arr.size > limit:
                return False
        elif isinstance(v, np.ndarray):
            if v.size > limit:
                return False
        elif hasattr(v, "get") or hasattr(v, "detach"):
            return False
    return True


def _run_compiled_for_ref(
    sched: Any, inputs: Mapping[str, Any], *, eff_target: str, queue: Any
) -> dict[str, np.ndarray]:
    from loopty.perf.cost_model import PerformanceWarning

    ref_in = _copy_inputs_for_parity(inputs, queue=queue)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PerformanceWarning)
        ret = _compile_runnable(sched, target=eff_target, queue=queue)(**ref_in)
    _sync_target(eff_target=eff_target, queue=queue)
    return _extract_host_outputs(ref_in, ret)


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
    from loopty.schedule import Schedule

    if baseline_schedule is not None:
        if hasattr(baseline_schedule, "compiled") and not callable(baseline_schedule):
            return _run_compiled_for_ref(
                baseline_schedule, inputs, eff_target=eff_target, queue=queue
            )
        if callable(baseline_schedule):
            ref_in = _copy_inputs_for_parity(inputs, queue=queue)
            ret = baseline_schedule(**ref_in)
            _sync_target(eff_target=eff_target, queue=queue)
            return _extract_host_outputs(ref_in, ret)

    def _try_native(fn: Any) -> dict[str, np.ndarray] | None:
        if eff_target == "c" and _can_run_native_fast(fn, inputs, flops=flops):
            ref_in = _copy_inputs_for_parity(inputs, queue=queue)
            try:
                return _extract_host_outputs(ref_in, fn(**ref_in))
            except (AttributeError, TypeError):
                return None
        return None

    if is_kernel:
        if (res := _try_native(kernel_or_builder)) is not None:
            return res
        if base_sched is not None and getattr(base_sched, "buildable", (False, ""))[0]:
            return _run_compiled_for_ref(
                base_sched, inputs, eff_target=eff_target, queue=queue
            )
        if callable(kernel_or_builder):
            ref_in = _copy_inputs_for_parity(inputs, queue=queue)
            return _extract_host_outputs(ref_in, kernel_or_builder(**ref_in))

    if survivors:
        src = getattr(survivors[0][3], "source", None)
        while isinstance(src, Schedule):
            src = getattr(src, "source", None)
        if src is not None:
            if (res := _try_native(src)) is not None:
                return res
            try:
                unsched = Schedule(src, target=target)
                if getattr(unsched, "buildable", (False, ""))[0]:
                    return _run_compiled_for_ref(
                        unsched, inputs, eff_target=eff_target, queue=queue
                    )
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
    parity_in = _copy_inputs_for_parity(inputs, queue=queue)
    ret = comp(**parity_in)
    _sync_target(eff_target=eff_target, queue=queue)
    got_outputs = _extract_host_outputs(parity_in, ret)

    for key in sorted(ref_outputs):
        if key not in got_outputs:
            return False, f"missing output {key!r} during parity verification"
        got, ref = np.asarray(got_outputs[key]), np.asarray(ref_outputs[key])
        if got.shape != ref.shape:
            return (
                False,
                f"output {key!r} shape mismatch: got {got.shape}, expected {ref.shape}",
            )
        if got.size == 0:
            continue
        is_exact = (
            np.issubdtype(ref.dtype, np.integer) or np.issubdtype(ref.dtype, np.bool_)
        ) and (
            np.issubdtype(got.dtype, np.integer) or np.issubdtype(got.dtype, np.bool_)
        )
        if is_exact:
            if not np.array_equal(got, ref):
                max_abs = int(
                    np.max(np.abs(got.astype(np.int64) - ref.astype(np.int64)))
                )
                return False, f"output {key!r} failed exact parity (max_abs={max_abs})"
        elif not np.allclose(got, ref, rtol=rtol, atol=atol, equal_nan=False):
            gf, rf = (
                got.astype(np.float64, copy=False),
                ref.astype(np.float64, copy=False),
            )
            if not np.all(np.isfinite(gf)) or not np.all(np.isfinite(rf)):
                return (
                    False,
                    f"output {key!r} failed parity: non-finite values "
                    f"(rtol={rtol:g}, atol={atol:g})",
                )
            ad = np.abs(gf - rf)
            rel = float(np.max(ad / np.maximum(np.abs(rf), 1e-12)))
            return (
                False,
                f"output {key!r} failed parity: max_abs={float(np.max(ad)):.3e}, "
                f"max_rel={rel:.3e} (rtol={rtol:g}, atol={atol:g})",
            )
    return True, ""


# }}}


# {{{ Persistent neutral JSON disk cache helpers


def _kernel_fingerprint(
    kernel_or_builder: Any, *, is_kernel: bool, baseline_schedule: Any
) -> str:
    if is_kernel and hasattr(kernel_or_builder, "term"):
        return _term_fingerprint(kernel_or_builder.term)
    h = hashlib.sha256()
    _hash_callable_into(
        h, kernel_or_builder, include_module=False, include_closures=True
    )
    if baseline_schedule is not None and hasattr(baseline_schedule, "term"):
        h.update(f"|base={_term_fingerprint(baseline_schedule.term)}".encode())
    return h.hexdigest()[:24]


def _space_hash(candidates: Sequence[Mapping[str, Any]], *, top_k: int) -> str:
    return _sha256_short(
        _canonical_json(
            {"candidates": [_json_safe(c) for c in candidates], "top_k": int(top_k)}
        ),
        24,
    )


def _cache_file_path(
    cache_dir: Path | str,
    *,
    kernel_fp: str,
    space_hash: str,
    eff_target: str,
    device_fp: str,
) -> Path:
    key_hash = _sha256_short(f"{kernel_fp}|{space_hash}|{eff_target}|{device_fp}", 24)
    return (
        Path(cache_dir)
        / f"autotune_{re.sub(r'[^A-Za-z0-9_.-]+', '_', eff_target)}_{key_hash}.json"
    )


_OPT_PROFILE_FLOATS = (
    "achieved_gbs",
    "achieved_gflops",
    "bw_roofline_pct",
    "compute_roofline_pct",
    "roofline_fraction",
    "ablation_ratio",
)


def _profile_to_dict(prof: ProfileReport) -> dict[str, Any]:
    return {
        "name": _sanitize_neutral_text(str(prof.name)),
        "target": str(prof.target),
        "median_ms": float(prof.median_ms),
        "p10_ms": float(prof.p10_ms),
        "p90_ms": float(prof.p90_ms),
        **{
            k: (float(v) if (v := getattr(prof, k)) is not None else None)
            for k in _OPT_PROFILE_FLOATS
        },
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
        **{
            k: (float(data[k]) if data.get(k) is not None else None)
            for k in _OPT_PROFILE_FLOATS
        },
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
    loaded = _read_json_file(cache_file)
    if loaded is None or loaded.get("format_version") != _CACHE_FORMAT_VERSION:
        return None
    if (
        loaded.get("kernel_fingerprint") != kernel_fp
        or loaded.get("space_hash") != space_hash
        or loaded.get("target") != eff_target
        or loaded.get("device_fingerprint") != dev.fingerprint
    ):
        return None
    if verify_parity:
        c_rtol, c_atol = loaded.get("rtol"), loaded.get("atol")
        if (
            loaded.get("verified_parity") is not True
            or c_rtol is None
            or c_atol is None
            or float(c_rtol) > rtol
            or float(c_atol) > atol
        ):
            return None
    raw_cfg = loaded.get("best_config")
    if not isinstance(raw_cfg, dict):
        return None

    raw_canon = _canonical_json(raw_cfg)
    best_cfg = next(
        (dict(c) for c in candidates if _canonical_json(c) == raw_canon), dict(raw_cfg)
    )

    from loopty.perf.cost_model import PerformanceWarning

    try:
        built = builder(best_cfg)
        best_sched, best_plan = (
            built if (isinstance(built, tuple) and len(built) == 2) else (built, None)
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", PerformanceWarning)
            best_comp = _compile_runnable(
                best_plan if best_plan is not None else best_sched,
                target=eff_target,
                queue=queue,
            )
        best_prof = _profile_from_dict(loaded["best_profile"], dev)
    except Exception:  # noqa: BLE001
        return None

    restored_trials = tuple(
        AutotuneTrial(
            config=dict(t_cfg)
            if isinstance(t_cfg := item.get("config", {}), dict)
            else {},
            status=(t_status := str(item.get("status", ""))),
            reason=str(item.get("reason", "")),
            static_score=float(item["static_score"])
            if item.get("static_score") is not None
            else None,
            median_ms=float(item["median_ms"])
            if item.get("median_ms") is not None
            else None,
            roofline_fraction=float(item["roofline_fraction"])
            if item.get("roofline_fraction") is not None
            else None,
            profile=best_prof
            if (t_status == "benchmarked" and _canonical_json(t_cfg) == raw_canon)
            else None,
        )
        for item in loaded.get("trials", ())
        if isinstance(item, dict)
    )
    return AutotuneResult(
        best_config=best_cfg,
        best_schedule=best_sched,
        best_compiled=best_comp,
        best_ms=float(loaded["best_ms"]),
        baseline_ms=float(loaded["baseline_ms"])
        if loaded.get("baseline_ms") is not None
        else None,
        speedup=float(loaded["speedup"]) if loaded.get("speedup") is not None else None,
        best_profile=best_prof,
        device=dev,
        trials=restored_trials,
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
    payload: dict[str, Any] = {
        "format_version": _CACHE_FORMAT_VERSION,
        "kernel_fingerprint": kernel_fp,
        "space_hash": space_hash,
        "target": eff_target,
        "device_fingerprint": dev.fingerprint,
        "device_label": _sanitize_neutral_text(dev.device_label),
        "best_config": _json_safe(result.best_config),
        "best_ms": float(result.best_ms),
        "baseline_ms": float(result.baseline_ms)
        if result.baseline_ms is not None
        else None,
        "speedup": float(result.speedup) if result.speedup is not None else None,
        "best_profile": _profile_to_dict(result.best_profile),
        "trials": [
            {
                "config": _json_safe(tr.config),
                "status": tr.status,
                "reason": _sanitize_neutral_text(tr.reason),
                "static_score": float(tr.static_score)
                if tr.static_score is not None
                else None,
                "median_ms": float(tr.median_ms) if tr.median_ms is not None else None,
                "roofline_fraction": float(tr.roofline_fraction)
                if tr.roofline_fraction is not None
                else None,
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
        _write_json_atomic(cache_file, payload, prefix=f".{cache_file.name}.")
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

    The space, the ranking and the measurements only choose among schedules that
    the checker accepted. A builder that returns a schedule of another kernel than
    ``baseline_schedule`` is refused, unless ``verify_parity=True`` compares the
    outputs on ``inputs`` instead, which is a test and no proof. Without a
    baseline, the builder is what says which kernel is meant.
    """
    from loopty.perf.cost_model import PerformanceWarning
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
    if baseline_schedule is not None and not verify_parity:
        builder = _of_the_baseline(builder, baseline_schedule)
    dev = (
        device_profile
        if device_profile is not None
        else calibrate_device(eff_target, device=queue)
    )
    candidates = space.candidates(max_candidates=max_candidates)

    cache_file: Path | None = None
    kernel_fp = s_hash = ""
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
        if (
            cached := _load_cached_result(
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
        ) is not None:
            return cached

    baseline_ms: float | None = None
    base_sched = (
        baseline_schedule
        if baseline_schedule is not None
        else (Schedule(kernel_or_builder, target=target) if is_kernel else None)
    )
    if base_sched is not None and getattr(base_sched, "buildable", (False, ""))[0]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", PerformanceWarning)
            baseline_ms = profile_kernel(
                base_sched,
                inputs,
                target=eff_target,
                queue=queue,
                device_profile=dev,
                flops=flops,
                bytes_moved=bytes_moved,
                warmup=warmup,
                repeats=repeats,
            ).median_ms

    # Stage 1: build + static verification + cost-model scoring (zero compiles)
    rejected_trials: list[AutotuneTrial] = []
    survivors: list[tuple[float, int, dict[str, Any], Any, Any]] = []
    for idx, cfg in enumerate(candidates):
        try:
            built = builder(cfg)
            sched, plan = (
                built
                if (isinstance(built, tuple) and len(built) == 2)
                else (built, None)
            )
        except IllegalCast as exc:
            rejected_trials.append(
                AutotuneTrial(cfg, "rejected_illegal_cast", str(exc))
            )
            continue
        except UnbuildableSchedule as exc:
            rejected_trials.append(AutotuneTrial(cfg, "rejected_unbuildable", str(exc)))
            continue
        except Exception as exc:  # noqa: BLE001
            rejected_trials.append(AutotuneTrial(cfg, "rejected_error", str(exc)))
            continue

        ok_static, score, reason = _static_rank_score(sched, eff_target, flops=flops)
        if not ok_static:
            rejected_trials.append(AutotuneTrial(cfg, "rejected_unbuildable", reason))
            continue
        survivors.append((score, idx, cfg, sched, plan))

    if not survivors:
        reasons = "; ".join(
            f"{t.config}: {t.status} ({t.reason})" for t in rejected_trials[:5]
        )
        raise RuntimeError(
            f"autotune found 0 valid schedules out of "
            f"{len(rejected_trials)} candidates: {reasons}"
        )

    survivors.sort(key=lambda item: (-item[0], item[1]))
    k_cut = max(1, top_k)
    selected, pruned = survivors[:k_cut], survivors[k_cut:]
    trials = [
        AutotuneTrial(
            config=cfg,
            status="pruned",
            reason="below static top_k cutoff",
            static_score=score,
        )
        for score, _idx, cfg, _s, _p in pruned
    ]

    ref_outputs = (
        _compute_reference_outputs(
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
        if verify_parity
        else None
    )

    # Stage 2: compile, verify parity (optional) & benchmark top_k
    best_entry: tuple[dict[str, Any], Any, Any, ProfileReport] | None = None
    stopped_early = False
    stop_reason = ""
    no_improve_streak = benchmarked_count = 0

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
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", PerformanceWarning)
                comp = _compile_runnable(
                    plan if plan is not None else sched, target=eff_target, queue=queue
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

        if verify_parity and ref_outputs is not None:
            try:
                ok_p, p_reason = _check_parity(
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
            if not ok_p:
                trials.append(
                    AutotuneTrial(
                        config=cfg,
                        status="rejected_parity",
                        reason=p_reason,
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
            best_entry, no_improve_streak = (cfg, sched, comp, prof), 0
        else:
            prev_ms = best_entry[3].median_ms
            if prof.median_ms < prev_ms:
                best_entry = (cfg, sched, comp, prof)
            no_improve_streak = (
                0
                if ((prev_ms - prof.median_ms) / max(prev_ms, 1e-12) >= min_improvement)
                else (no_improve_streak + 1)
            )

        benchmarked_count += 1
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
        if parity_fails := [t for t in trials if t.status == "rejected_parity"]:
            reasons = "; ".join(f"{t.config}: {t.reason}" for t in parity_fails[:5])
            raise RuntimeError(
                f"autotune: all top_k candidates failed parity verification: {reasons}"
            )
        raise RuntimeError(
            "autotune: all top_k candidates failed during compilation/run"
        )

    best_cfg, best_sched, best_comp, best_prof = best_entry
    result = AutotuneResult(
        best_config=best_cfg,
        best_schedule=best_sched,
        best_compiled=best_comp,
        best_ms=best_prof.median_ms,
        baseline_ms=baseline_ms,
        speedup=(baseline_ms / best_prof.median_ms)
        if (baseline_ms is not None and best_prof.median_ms > 0)
        else None,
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
