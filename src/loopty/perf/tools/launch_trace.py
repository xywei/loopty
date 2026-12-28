"""Zero-overhead execution tracer for compiled loopty launches."""

from __future__ import annotations

import json
import statistics
import sys
import threading
from collections import defaultdict
from collections.abc import Mapping
from contextvars import Token
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from loopty.backends.hooks import ACTIVE_LAUNCH_OBSERVER, CONTRACT_SINK

__all__ = [
    "LaunchRecord",
    "LaunchTracer",
    "trace_launches",
]


@dataclass
class LaunchRecord:
    """Telemetry recorded for a single compiled kernel launch."""

    kernel_name: str
    specialization: str
    shapes: dict[str, tuple[int, ...]]
    global_size: tuple[int, ...] | None
    local_size: tuple[int, ...] | None
    host_ms: float
    device_ms: float | None
    contract_check_ms: float
    unchecked_args: tuple[str, ...]
    checked_args: tuple[str, ...] = ()
    _host_start_ns: int = field(default=0, repr=False, compare=False)
    _host_end_ns: int = field(default=0, repr=False, compare=False)
    _device_start_ns: int | None = field(default=None, repr=False, compare=False)
    _device_end_ns: int | None = field(default=None, repr=False, compare=False)


_ACTIVE_TRACER = ACTIVE_LAUNCH_OBSERVER
_CONTRACT_SINK = CONTRACT_SINK


def _queue_has_profiling(queue: Any) -> bool:
    """Return True if ``queue`` is a pyopencl CommandQueue with profiling enabled."""
    if queue is None:
        return False
    cl = sys.modules.get("pyopencl")
    if cl is None:
        try:
            import pyopencl as cl
        except ImportError:
            return False
    try:
        return bool(
            getattr(queue, "properties", 0)
            & cl.command_queue_properties.PROFILING_ENABLE
        )
    except Exception:  # noqa: BLE001
        return False


def format_specialization(source: Any, extra: str = "") -> str:
    """Format DType/Const bindings and optional extra tag (e.g. adaptive tile)."""
    parts: list[str] = []
    cur, seen = source, set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        for dt, val in (getattr(cur, "_type_bindings", None) or {}).items():
            vname = getattr(val, "name", None)
            if vname is None:
                try:
                    vname = np.dtype(val).name
                except Exception:  # noqa: BLE001
                    vname = str(val)
            parts.append(f"{getattr(dt, 'name', str(dt))}={vname}")
        for k, v in (getattr(cur, "_const_values", None) or {}).items():
            parts.append(f"{k}={v!r}")
        if parts:
            break
        cur = getattr(cur, "source", None) or getattr(cur, "_source", None)
    if extra:
        parts.append(extra)
    return ", ".join(parts)


def extract_shapes(supplied: Mapping[str, Any]) -> dict[str, tuple[int, ...]]:
    from loopty.backends.compiled import Rows

    shapes: dict[str, tuple[int, ...]] = {}
    for name, val in supplied.items():
        if isinstance(val, Rows):
            shapes[name] = (int(val.nrows), int(val.values.shape[0]))
        elif getattr(val, "is_ragged", False):
            nrows = (
                int(val.nrows)
                if hasattr(val, "nrows")
                else max(0, int(val.offsets.shape[0]) - 1)
            )
            shapes[name] = (nrows, int(val.numpy().shape[0]))
        elif isinstance(sh := getattr(val, "shape", None), tuple):
            shapes[name] = tuple(int(d) for d in sh)
    return shapes


def extract_grid_sizes(
    kernel: Any, sizes: Mapping[str, int], call: Mapping[str, Any] | None = None
) -> tuple[tuple[int, ...] | None, tuple[int, ...] | None]:
    if kernel is None:
        return None, None
    try:
        from loopty.ir.expr import eval_expr

        g_exprs, l_exprs = (
            kernel.default_entrypoint.get_grid_size_upper_bounds_as_exprs(
                kernel.callables_table
            )
        )
        env = {k: int(v) for k, v in sizes.items()}
        for k, v in (call or {}).items():
            if isinstance(v, int | np.integer) and not isinstance(v, bool):
                env.setdefault(k, int(v))

        def _eval_dims(exprs: Any) -> tuple[int, ...] | None:
            if not exprs:
                return None
            return tuple(
                int(e) if isinstance(e, int | np.integer) else int(eval_expr(e, env))
                for e in exprs
            )

        grid, local = _eval_dims(g_exprs), _eval_dims(l_exprs)
        if grid is None and local is None:
            return None, None
        ndim = max(len(grid or ()), len(local or ()))
        g_pad = (grid or ()) + (1,) * (ndim - len(grid or ()))
        l_pad = (local or ()) + (1,) * (ndim - len(local or ()))
        return tuple(gd * ld for gd, ld in zip(g_pad, l_pad, strict=True)), local
    except Exception:  # noqa: BLE001
        return None, None


class LaunchTracer:
    """Context manager collecting :class:`LaunchRecord` entries for compiled runs."""

    def __init__(self, queue: Any = None, *, profile: bool = False) -> None:
        self.queue = queue
        self.profile = bool(profile)
        self._records: list[LaunchRecord] = []
        self._pending: list[tuple[int, Any]] = []
        self._prof_queues: dict[tuple[int, int], Any] = {}
        self._token: Token[LaunchTracer | None] | None = None
        self._lock = threading.RLock()

    def __enter__(self) -> LaunchTracer:
        self._token = _ACTIVE_TRACER.set(self)
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self._token is not None:
            _ACTIVE_TRACER.reset(self._token)
            self._token = None
        self._resolve_events()

    def profiling_queue_for(self, queue: Any) -> Any:
        if queue is None or not self.profile or _queue_has_profiling(queue):
            return queue
        try:
            import pyopencl as cl

            ctx, dev = queue.context, queue.device
            key = (getattr(ctx, "int_ptr", id(ctx)), getattr(dev, "int_ptr", id(dev)))
            with self._lock:
                if (pq := self._prof_queues.get(key)) is None:
                    pq = cl.CommandQueue(
                        ctx,
                        device=dev,
                        properties=cl.command_queue_properties.PROFILING_ENABLE,
                    )
                    self._prof_queues[key] = pq
                return pq
        except Exception:  # noqa: BLE001
            return queue

    def record(self, rec: LaunchRecord, event: Any = None) -> None:
        with self._lock:
            idx = len(self._records)
            self._records.append(rec)
            if event is not None:
                self._pending.append((idx, event))

    def on_launch(
        self,
        *,
        kernel_name: str,
        source: Any,
        trace_spec: str,
        supplied: Mapping[str, Any],
        base_kernel: Any,
        sizes: Mapping[str, int],
        call: Mapping[str, Any],
        is_device: bool,
        host_start_ns: int,
        host_end_ns: int,
        contract_check_ms: float,
        checked_args: tuple[str, ...],
        unchecked_args: tuple[str, ...],
        event: Any = None,
    ) -> None:
        g_size, l_size = (
            extract_grid_sizes(base_kernel, sizes, call) if is_device else (None, None)
        )
        self.record(
            LaunchRecord(
                kernel_name=kernel_name,
                specialization=format_specialization(source, trace_spec),
                shapes=extract_shapes(supplied),
                global_size=g_size,
                local_size=l_size,
                host_ms=(host_end_ns - host_start_ns) * 1e-6,
                device_ms=None,
                contract_check_ms=contract_check_ms,
                unchecked_args=unchecked_args,
                checked_args=checked_args,
                _host_start_ns=host_start_ns,
                _host_end_ns=host_end_ns,
            ),
            event=event,
        )

    def _resolve_events(self) -> None:
        with self._lock:
            pending, self._pending = self._pending, []
        for idx, event in pending:
            try:
                event.wait()
                start_ns, end_ns = int(event.profile.start), int(event.profile.end)
                with self._lock:
                    rec = self._records[idx]
                    rec.device_ms = (end_ns - start_ns) * 1e-6
                    rec._device_start_ns, rec._device_end_ns = start_ns, end_ns
            except Exception:  # noqa: BLE001
                with self._lock:
                    self._records[idx].device_ms = None

    @property
    def records(self) -> list[LaunchRecord]:
        self._resolve_events()
        with self._lock:
            return list(self._records)

    def clear(self) -> None:
        with self._lock:
            self._records.clear()
            self._pending.clear()

    def summary(self) -> str:
        recs = self.records
        if not recs:
            return "Launch trace: no launches recorded."
        groups: dict[str, list[LaunchRecord]] = defaultdict(list)
        for r in recs:
            groups[
                f"{r.kernel_name} [{r.specialization}]"
                if r.specialization
                else r.kernel_name
            ].append(r)

        headers = (
            "Kernel",
            "Count",
            "Host total (ms)",
            "Host med (ms)",
            "Dev total (ms)",
            "Dev med (ms)",
            "Overhead %",
            "Contract (ms)",
        )
        rows: list[tuple[str, ...]] = []
        warnings_list: list[str] = []
        for label, grp in groups.items():
            host_vals = [r.host_ms for r in grp]
            host_tot, host_med = sum(host_vals), statistics.median(host_vals)
            dev_vals = [r.device_ms for r in grp if r.device_ms is not None]
            contract_tot = sum(r.contract_check_ms for r in grp)
            if dev_vals:
                dev_tot, dev_med = sum(dev_vals), statistics.median(dev_vals)
                ovh = (
                    max(0.0, 100.0 * (host_tot - dev_tot) / host_tot)
                    if host_tot > 0
                    else 0.0
                )
                dev_cols = (f"{dev_tot:.3f}", f"{dev_med:.3f}", f"{ovh:.1f}%")
            else:
                dev_cols = ("n/a", "n/a", "n/a")
            rows.append(
                (
                    label,
                    str(len(grp)),
                    f"{host_tot:.3f}",
                    f"{host_med:.3f}",
                    *dev_cols,
                    f"{contract_tot:.3f}",
                )
            )

            checked_counts: dict[str, int] = defaultdict(int)
            for r in grp:
                for a in r.checked_args:
                    checked_counts[a] += 1
            if checked_counts:
                arg_list = ", ".join(
                    f"{a} ({c}x)" for a, c in sorted(checked_counts.items())
                )
                hint_args = ", ".join(repr(a) for a in sorted(checked_counts))
                warnings_list.append(
                    f"  WARNING [{label}]: CallContract value checks ran for "
                    f"{arg_list} ({contract_tot:.3f} ms total). "
                    f"Use .checking_once({hint_args}) to cache per buffer."
                )

        widths = [
            max(len(headers[i]), *(len(row[i]) for row in rows))
            for i in range(len(headers))
        ]

        def _fmt_row(vals: tuple[str, ...]) -> str:
            return "  ".join(
                [
                    vals[0].ljust(widths[0]),
                    *(vals[i].rjust(widths[i]) for i in range(1, len(vals))),
                ]
            )

        lines = [
            _fmt_row(headers),
            "  ".join("-" * w for w in widths),
            *(_fmt_row(row) for row in rows),
        ]
        if warnings_list:
            lines.extend(["", "Contract check warnings:", *warnings_list])
        return "\n".join(lines)

    def to_chrome_trace(self, path: str | Path) -> Path:
        recs = self.records
        out_path = Path(path)
        events: list[dict[str, Any]] = [
            {
                "name": "process_name",
                "ph": "M",
                "pid": 1,
                "args": {"name": "Loopty Host (Python)"},
            },
            {
                "name": "process_name",
                "ph": "M",
                "pid": 2,
                "args": {"name": "Loopty OpenCL Device"},
            },
        ]
        if recs:
            base_host = min(r._host_start_ns for r in recs)
            dev_starts = [
                r._device_start_ns for r in recs if r._device_start_ns is not None
            ]
            base_dev = min(dev_starts) if dev_starts else 0
            for idx, r in enumerate(recs):
                meta = {
                    "launch_index": idx,
                    "specialization": r.specialization,
                    "shapes": {k: list(v) for k, v in r.shapes.items()},
                    "global_size": list(r.global_size)
                    if r.global_size is not None
                    else None,
                    "local_size": list(r.local_size)
                    if r.local_size is not None
                    else None,
                    "contract_check_ms": r.contract_check_ms,
                    "checked_args": list(r.checked_args),
                    "unchecked_args": list(r.unchecked_args),
                }
                events.append(
                    {
                        "name": r.kernel_name,
                        "cat": "loopty.host",
                        "ph": "X",
                        "ts": round((r._host_start_ns - base_host) * 1e-3, 3),
                        "dur": round(r.host_ms * 1e3, 3),
                        "pid": 1,
                        "tid": 1,
                        "args": meta,
                    }
                )
                if r.device_ms is not None and r._device_start_ns is not None:
                    events.append(
                        {
                            "name": r.kernel_name,
                            "cat": "loopty.device",
                            "ph": "X",
                            "ts": round((r._device_start_ns - base_dev) * 1e-3, 3),
                            "dur": round(r.device_ms * 1e3, 3),
                            "pid": 2,
                            "tid": 1,
                            "args": meta,
                        }
                    )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps({"traceEvents": events, "displayTimeUnit": "ms"}, indent=2),
            encoding="utf-8",
        )
        return out_path

    def __repr__(self) -> str:
        return f"<LaunchTracer records={len(self._records)} profile={self.profile}>"


def trace_launches(queue: Any = None, *, profile: bool = False) -> LaunchTracer:
    """Create a :class:`LaunchTracer` context manager for compiled calls."""
    return LaunchTracer(queue=queue, profile=profile)
