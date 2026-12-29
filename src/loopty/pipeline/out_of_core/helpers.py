"""Helpers for arrays, dtypes, events, and backend detection."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np


# {{{ Helpers for arrays, dtypes, and backend detection


def _is_device_array(value: Any) -> bool:
    mod = type(value).__module__.split(".", 1)[0]
    return (
        mod in ("pyopencl", "cupy")
        or hasattr(value, "__cuda_array_interface__")
        or (
            hasattr(value, "context")
            and hasattr(value, "size")
            and hasattr(value, "flags")
        )
    )


def _is_array_like(value: Any) -> bool:
    import numpy as np

    if isinstance(value, np.ndarray):
        return True
    return (
        hasattr(value, "shape")
        and hasattr(value, "dtype")
        and hasattr(value, "__getitem__")
        and not _is_device_array(value)
    )


def _device_nbytes(value: Any) -> int:
    if not _is_device_array(value):
        return 0
    if hasattr(value, "nbytes"):
        return int(value.nbytes)
    if hasattr(value, "size") and isinstance(value.size, int):
        return int(value.size)
    return 0


def _as_host_contiguous(value: Any) -> np.ndarray:
    import numpy as np

    if (
        hasattr(value, "numpy")
        and callable(value.numpy)
        and not isinstance(value, np.ndarray)
    ):
        value = value.numpy()
    arr = np.asarray(value)
    return arr if arr.flags.c_contiguous else np.ascontiguousarray(arr)


def _spec_tail_nbytes(tail_shape: tuple[int, ...], dtype: Any) -> int:
    import numpy as np

    elems = 1
    for dim in tail_shape:
        elems *= int(dim)
    return elems * np.dtype(dtype).itemsize


def _tail_nbytes(shape: tuple[int, ...], dtype: Any) -> int:
    return _spec_tail_nbytes(shape[1:], dtype)


def _shape_nbytes(shape: tuple[int, ...], dtype: Any) -> int:
    import numpy as np

    return int(np.prod(shape, dtype=np.int64)) * np.dtype(dtype).itemsize


def _normalize_backend(
    backend: str | None,
    runner: Any,
    queue: Any,
    h2d_queue: Any,
    d2h_queue: Any,
    compute_stream: Any,
    h2d_stream: Any,
    d2h_stream: Any,
) -> str:
    if backend is not None:
        key = backend.strip().lower()
        if key in ("cpu", "numpy"):
            return "cpu"
        if key in ("opencl", "cl"):
            return "opencl"
        if key == "cuda":
            return "cuda"
        raise ValueError(
            f"unknown out-of-core backend {backend!r}; "
            "expected 'cpu', 'opencl', or 'cuda'"
        )
    if queue is not None or h2d_queue is not None or d2h_queue is not None:
        return "opencl"
    if (
        compute_stream is not None
        or h2d_stream is not None
        or d2h_stream is not None
    ):
        return "cuda"
    target = getattr(runner, "target", None)
    return target if target in ("opencl", "cuda") else "cpu"


def _event_elapsed_ms(ev: Any) -> float | None:
    if ev is None:
        return None
    try:
        prof = ev.profile
        if prof.end >= prof.start:
            return float(prof.end - prof.start) * 1e-6
    except Exception:  # noqa: BLE001
        return None
    return None


def _dedup_events_local(events: Sequence[Any]) -> list[Any]:
    seen: set[int] = set()
    out: list[Any] = []
    for ev in events:
        if ev is not None and (eid := id(ev)) not in seen:
            seen.add(eid)
            out.append(ev)
    return out


def _normalize_wait_for_local(wait_for: Any) -> list[Any]:
    if wait_for is None:
        return []
    if isinstance(wait_for, list | tuple | set | frozenset):
        return [ev for ev in wait_for if ev is not None]
    return [wait_for]


def _normalize_checking_once_local(checking_once: Any) -> tuple[str, ...]:
    if not checking_once:
        return ()
    return (checking_once,) if isinstance(checking_once, str) else tuple(checking_once)


# }}}
