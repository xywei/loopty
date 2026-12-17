"""Typed parallel algorithms for host NumPy and OpenCL device arrays.

Provides portable, zero-host-round-trip (on OpenCL) implementations of the core
data-parallel primitives needed for sparse/CSR and adaptive-tree workloads:

* :func:`scan_sum` — multi-block parallel prefix sum (inclusive, exclusive, or
  exclusive with trailing total for CSR offsets).
* :func:`compact` and :func:`compact_indices` — stream compaction of 1-D or
  2-D arrays and active index extraction.
* :func:`csr_bin` — parallel CSR binning (atomic or stable, optionally wrapped
  in :class:`loopty.Rows`).
* :func:`radix_sort_pairs` — portable stable LSD radix sort for non-negative
  32-bit and 64-bit integer keys with optional payload permutation.
* :func:`unique_sorted` — run-boundary deduplication on sorted 1-D arrays with
  optional run counts and first-occurrence offsets.
* :func:`lower_bound` — parallel ``O(log n)`` binary search matching
  ``numpy.searchsorted(..., side="left")``.
* :func:`segmented_sort` — per-row parallel segmented sort on ``(values,
  offsets)`` or :class:`loopty.Rows` (for CSR row canonicalization).

This module preserves loopty's lazy import hygiene: importing it loads neither
``loopy``, ``islpy``, nor ``pyopencl`` until an OpenCL device array is passed.
All compiled OpenCL kernels and Loopty schedules are cached weakly per
``pyopencl.Context``.
"""

from __future__ import annotations

import threading
import weakref
from collections.abc import Callable
from typing import Any

import numpy as np

from loopty.compiled import (
    Rows,
    _dedup_events,
    _inner_context,
    _normalize_wait_for,
    on_a_device,
)

__all__ = [
    "compact",
    "compact_indices",
    "csr_bin",
    "last_event",
    "lower_bound",
    "radix_sort_pairs",
    "scan_sum",
    "segmented_sort",
    "unique_sorted",
]

#: Default elements per thread/block for multi-block parallel prefix sum.
_SCAN_BLOCK_SIZE = 128

#: Radix sort parameters: 4-bit digits (16 buckets) and block tile size.
_RADIX_BITS = 4
_RADIX_BUCKETS = 1 << _RADIX_BITS
_RADIX_BLOCK_SIZE = 128

#: Supported numeric dtypes for prefix sums.
_SCAN_DTYPES = frozenset(
    {
        np.dtype(np.int32),
        np.dtype(np.int64),
        np.dtype(np.uint32),
        np.dtype(np.uint64),
        np.dtype(np.float32),
        np.dtype(np.float64),
    }
)

#: Supported key dtypes for radix sort and their effective non-negative bit width.
_RADIX_KEY_MAX_BITS: dict[np.dtype, int] = {
    np.dtype(np.int32): 31,
    np.dtype(np.uint32): 32,
    np.dtype(np.int64): 63,
    np.dtype(np.uint64): 64,
}

#: OpenCL C type names for supported scalar dtypes.
_CL_CTYPE: dict[np.dtype, str] = {
    np.dtype(np.bool_): "uchar",
    np.dtype(np.int8): "char",
    np.dtype(np.uint8): "uchar",
    np.dtype(np.int32): "int",
    np.dtype(np.uint32): "uint",
    np.dtype(np.int64): "long",
    np.dtype(np.uint64): "ulong",
    np.dtype(np.float32): "float",
    np.dtype(np.float64): "double",
}

#: Thread-local state storing the most recent OpenCL event from this module.
_TLS = threading.local()

#: Weak per-OpenCL-context cache of compiled OpenCL C programs/kernels.
_CL_CACHE_LOCK = threading.RLock()
_CL_CACHE: weakref.WeakKeyDictionary[Any, dict[tuple[Any, ...], Any]] = (
    weakref.WeakKeyDictionary()
)

#: Lazy singleton holding Loopty @kernel schedules used by OpenCL primitives.
_LOOPTY_KERNELS_LOCK = threading.RLock()
_LOOPTY_KERNELS: dict[str, Any] | None = None


def last_event() -> Any:
    """Return the OpenCL ``cl.Event`` from the calling thread's last algorithm call.

    Returns ``None`` on host NumPy calls or before any OpenCL algorithm has run
    on the current thread.
    """
    return getattr(_TLS, "last_event", None)


def _set_last_event(event: Any) -> None:
    _TLS.last_event = event


# {{{ OpenCL helpers, context caching, and lazy Loopty @kernel schedules


def _is_array(value: Any) -> bool:
    return isinstance(value, np.ndarray) or on_a_device(value)


def _resolve_queue(arr: Any, queue: Any) -> Any:
    if queue is not None:
        return queue
    q = getattr(arr, "queue", None)
    if q is None:
        raise TypeError(
            "an OpenCL CommandQueue is required for device arrays without an "
            "attached queue: pass queue=..."
        )
    return q


def _collect_wait(wait_for: Any, *arrays: Any) -> list[Any] | None:
    events: list[Any] = _normalize_wait_for(wait_for)
    for arr in arrays:
        if arr is None:
            continue
        if isinstance(arr, Rows):
            for part in (arr.values, arr.offsets):
                ev = getattr(part, "events", None)
                if ev:
                    events.extend(ev)
        elif on_a_device(arr):
            ev = getattr(arr, "events", None)
            if ev:
                events.extend(ev)
    return _dedup_events(events)


def _record_event(event: Any, *outputs: Any) -> None:
    _set_last_event(event)
    if event is None:
        return
    for out in outputs:
        if out is None:
            continue
        if isinstance(out, Rows):
            for part in (out.values, out.offsets):
                if on_a_device(part):
                    part.add_event(event)
        elif on_a_device(out):
            out.add_event(event)


def _ensure_contiguous_device(
    arr: Any, queue: Any, wait_for: Any = None
) -> tuple[Any, Any]:
    """Return ``(contiguous_arr, wait_events)`` without copying contiguous views."""
    if arr.flags.c_contiguous:
        return arr, wait_for
    import pyopencl.array as cla

    if wait_for:
        for ev in wait_for:
            ev.wait()
    copied = arr.copy(queue=queue)
    if not isinstance(copied, cla.Array):
        copied = cla.to_device(queue, copied)
    return copied, _collect_wait(None, copied)


def _elem_offset(arr: Any) -> np.int64:
    """Element offset of a contiguous ``cla.Array`` view in its underlying buffer."""
    byte_off = int(getattr(arr, "offset", 0))
    itemsize = int(np.dtype(arr.dtype).itemsize)
    if byte_off % itemsize != 0:
        raise ValueError(
            f"device array byte offset {byte_off} is not aligned to "
            f"element size {itemsize}"
        )
    return np.int64(byte_off // itemsize)


def _cl_dtype_ctype(dtype: np.dtype) -> str:
    dt = np.dtype(dtype)
    ctype = _CL_CTYPE.get(dt)
    if ctype is None:
        raise TypeError(f"unsupported OpenCL scalar dtype {dt}")
    return ctype


def _fp64_pragma(*dtypes: np.dtype) -> str:
    if any(np.dtype(dt) == np.dtype(np.float64) for dt in dtypes):
        return (
            "#if defined(cl_khr_fp64)\n"
            "#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n"
            "#endif\n"
        )
    return ""


def _get_cl_kernel(
    context: Any,
    key: tuple[Any, ...],
    source_fn: Callable[[], str],
    kernel_name: str,
) -> Any:
    """Compile and cache an OpenCL kernel weakly per ``cl.Context``."""
    with _CL_CACHE_LOCK:
        bucket = _CL_CACHE.get(context)
        if bucket is None:
            bucket = {}
            _CL_CACHE[context] = bucket
        cached = bucket.get(key)
        if cached is not None:
            return cached

    import pyopencl as cl

    inner_ctx = _inner_context(context)
    prg = cl.Program(inner_ctx, source_fn()).build()
    knl = getattr(prg, kernel_name)
    with _CL_CACHE_LOCK:
        bucket = _CL_CACHE.get(context)
        if bucket is None:
            bucket = {}
            _CL_CACHE[context] = bucket
        return bucket.setdefault(key, knl)


def _device_copy_scalar(
    queue: Any,
    dst: Any,
    dst_index: int,
    src: Any,
    src_index: int,
    wait_for: Any = None,
) -> Any:
    """Copy a single scalar element on-device without a host round-trip."""
    import pyopencl as cl

    itemsize = int(np.dtype(dst.dtype).itemsize)
    if int(np.dtype(src.dtype).itemsize) != itemsize:
        raise TypeError(
            f"scalar device copy requires matching itemsize, "
            f"got {src.dtype} -> {dst.dtype}"
        )
    dst_off = int(getattr(dst, "offset", 0)) + int(dst_index) * itemsize
    src_off = int(getattr(src, "offset", 0)) + int(src_index) * itemsize
    return cl.enqueue_copy(
        queue,
        dst.base_data,
        src.base_data,
        dst_offset=dst_off,
        src_offset=src_off,
        byte_count=itemsize,
        wait_for=wait_for,
    )


def _device_fill_zero(queue: Any, arr: Any, wait_for: Any = None) -> Any:
    """Fill a non-empty device array with zero asynchronously and return its event."""
    if arr.size == 0:
        return None
    arr.fill(0, queue=queue, wait_for=wait_for)
    evs = getattr(arr, "events", None)
    return evs[-1] if evs else None


def _get_loopty_schedules() -> dict[str, Any]:
    """Lazily load and schedule verified Loopty ``@kernel`` building blocks."""
    global _LOOPTY_KERNELS  # noqa: PLW0603
    if _LOOPTY_KERNELS is not None:
        return _LOOPTY_KERNELS
    with _LOOPTY_KERNELS_LOCK:
        if _LOOPTY_KERNELS is not None:
            return _LOOPTY_KERNELS
        from loopty.stdlib._algorithms_kernels import build_opencl_schedules

        _LOOPTY_KERNELS = build_opencl_schedules()
        return _LOOPTY_KERNELS


# }}}


# {{{ 1. Typed Parallel Prefix Sum: scan_sum


def _scan_output_dtype(arr: Any, out: Any) -> np.dtype:
    if out is not None:
        out_dt = np.dtype(out.dtype)
        if out_dt not in _SCAN_DTYPES:
            raise TypeError(
                "scan_sum output dtype must be "
                "int32/int64/uint32/uint64/float32/float64, "
                f"got {out_dt}"
            )
        return out_dt
    arr_dt = np.dtype(arr.dtype)
    if arr_dt == np.dtype(np.bool_):
        return np.dtype(np.int64)
    if arr_dt in _SCAN_DTYPES:
        return arr_dt
    raise TypeError(
        "scan_sum supports int32/int64/uint32/uint64/float32/float64/bool, "
        f"got {arr_dt}"
    )


def _scan_sum_opencl_impl(
    arr: Any,
    *,
    exclusive: bool,
    with_total: bool,
    out: Any,
    queue: Any,
    wait_for: Any,
    block_size: int = _SCAN_BLOCK_SIZE,
) -> tuple[Any, Any]:
    """Multi-level parallel prefix sum on OpenCL using verified Loopty kernels."""
    import pyopencl as cl
    import pyopencl.array as cla

    n = int(arr.shape[0])
    out_len = n + 1 if with_total else n
    out_dt = _scan_output_dtype(arr, out)

    if out is None:
        out = cla.empty(queue, (out_len,), out_dt)
    cur_wait = _collect_wait(wait_for, arr, out)

    if n == 0:
        if with_total:
            ev = _device_fill_zero(queue, out, wait_for=cur_wait)
            return out, ev
        return out, None

    # Cast or densify input if needed so Loopty kernels see contiguous out_dt.
    if np.dtype(arr.dtype) == np.dtype(np.bool_):
        arr_c, cur_wait = _ensure_contiguous_device(arr, queue, cur_wait)
        flags_i32 = cla.empty(queue, (n,), np.int32)
        ev_f = _get_loopty_schedules()["mask_to_int32"].launch(
            queue, arr_c, flags_i32, wait_for=cur_wait, auto_events=False
        )
        if out_dt == np.dtype(np.int32):
            inp = flags_i32
            cur_wait = _dedup_events([ev_f, *(_collect_wait(None, out) or ())])
        else:
            ev_f.wait()
            inp = flags_i32.astype(out_dt, queue=queue)
            cur_wait = _collect_wait(None, inp, out)
    elif np.dtype(arr.dtype) != out_dt:
        if cur_wait:
            for ev in cur_wait:
                ev.wait()
        inp = arr.astype(out_dt, queue=queue)
        cur_wait = _collect_wait(None, inp, out)
    else:
        inp, cur_wait = _ensure_contiguous_device(arr, queue, cur_wait)

    # Check if output buffer aliases input buffer (e.g. in-place scan_sum(a, out=a)).
    inp_base = getattr(inp, "base_data", None)
    out_base = getattr(out, "base_data", None)
    aliased = (
        inp_base is not None
        and out_base is not None
        and getattr(inp_base, "int_ptr", id(inp_base))
        == getattr(out_base, "int_ptr", id(out_base))
    )

    schedules = _get_loopty_schedules()
    s_block_scan = schedules["block_scan"]
    s_block_add = schedules["block_add_offset"]

    n_blocks = (n + block_size - 1) // block_size
    block_sums = cla.empty(queue, (n_blocks,), out_dt)

    if n_blocks == 1:
        target = cla.empty(queue, (n,), out_dt) if aliased else out[:n]
        ev_scan = s_block_scan.launch(
            queue,
            inp,
            target,
            block_sums,
            block_size=block_size,
            exclusive=exclusive,
            wait_for=cur_wait,
            auto_events=False,
        )
        final_ev = ev_scan
        if aliased:
            itemsize = int(out_dt.itemsize)
            final_ev = cl.enqueue_copy(
                queue,
                out.base_data,
                target.base_data,
                dst_offset=int(getattr(out, "offset", 0)),
                src_offset=int(getattr(target, "offset", 0)),
                byte_count=n * itemsize,
                wait_for=[ev_scan],
            )
        if with_total:
            final_ev = _device_copy_scalar(
                queue, out, n, block_sums, 0, wait_for=[final_ev]
            )
        return out, final_ev

    # Multi-block path: block scan -> recursive block_sums scan -> add offsets.
    local_out = cla.empty(queue, (n,), out_dt)
    ev_local = s_block_scan.launch(
        queue,
        inp,
        local_out,
        block_sums,
        block_size=block_size,
        exclusive=exclusive,
        wait_for=cur_wait,
        auto_events=False,
    )
    block_offs, ev_rec = _scan_sum_opencl_impl(
        block_sums,
        exclusive=True,
        with_total=with_total,
        out=None,
        queue=queue,
        wait_for=[ev_local],
        block_size=block_size,
    )
    add_wait = _dedup_events([ev_local, ev_rec])
    ev_add = s_block_add.launch(
        queue,
        local_out,
        block_offs[:n_blocks],
        out[:n],
        block_size=block_size,
        wait_for=add_wait,
        auto_events=False,
    )
    final_ev = ev_add
    if with_total:
        final_ev = _device_copy_scalar(
            queue,
            out,
            n,
            block_offs,
            n_blocks,
            wait_for=_dedup_events([ev_rec, ev_add]),
        )
    return out, final_ev


def scan_sum(
    arr: Any,
    *,
    exclusive: bool = False,
    with_total: bool = False,
    out: Any = None,
    queue: Any = None,
    wait_for: Any = None,
) -> Any:
    """Compute a parallel prefix sum along a 1-D host or OpenCL device array.

    Parameters
    ----------
    arr:
        1-D ``numpy.ndarray`` or ``pyopencl.array.Array`` of dtype
        ``int32``, ``int64``, ``uint32``, ``uint64``, ``float32``, ``float64``,
        or ``bool``.
    exclusive:
        When ``False`` (default), computes the inclusive scan
        ``out[i] = sum(arr[:i + 1])``. When ``True``, computes the exclusive
        scan ``out[0] = 0``, ``out[i] = sum(arr[:i])``.
    with_total:
        Requires ``exclusive=True``. Allocates/writes length ``len(arr) + 1``
        with ``out[0] = 0`` and ``out[n] = sum(arr)`` (CSR offset layout).
    out:
        Optional pre-allocated output array of matching backend and shape.
    queue:
        Optional ``pyopencl.CommandQueue`` (inferred from ``arr.queue`` when
        omitted on OpenCL).
    wait_for:
        Optional ``cl.Event`` or iterable of events to wait on before launching.

    Returns
    -------
    The scanned array (same array type as ``arr``). On OpenCL, updates
    :func:`last_event` and attaches the completion event to the returned array.
    """
    if not _is_array(arr):
        raise TypeError(
            f"scan_sum expects a numpy.ndarray or pyopencl.array.Array, "
            f"got {type(arr).__name__}"
        )
    if len(arr.shape) != 1:
        raise ValueError(f"scan_sum expects a 1-D array, got shape {tuple(arr.shape)}")
    if with_total and not exclusive:
        raise ValueError("with_total=True requires exclusive=True")

    n = int(arr.shape[0])
    out_len = n + 1 if with_total else n
    is_dev = on_a_device(arr)

    if out is not None:
        if not _is_array(out) or on_a_device(out) != is_dev:
            raise TypeError(
                "scan_sum 'out' must be on the same backend (host/device) as 'arr'"
            )
        if len(out.shape) != 1 or int(out.shape[0]) != out_len:
            raise ValueError(
                f"scan_sum 'out' must have shape ({out_len},), got {tuple(out.shape)}"
            )

    out_dt = _scan_output_dtype(arr, out)

    if is_dev:
        q = _resolve_queue(arr, queue)
        result, ev = _scan_sum_opencl_impl(
            arr,
            exclusive=exclusive,
            with_total=with_total,
            out=out,
            queue=q,
            wait_for=wait_for,
        )
        _record_event(ev, result)
        return result

    # Host NumPy path
    _set_last_event(None)
    result = np.empty((out_len,), dtype=out_dt) if out is None else out
    if n == 0:
        if with_total:
            result[0] = 0
        return result
    if not exclusive:
        np.cumsum(arr, dtype=out_dt, out=result)
        return result
    if with_total:
        result[0] = 0
        np.cumsum(arr, dtype=out_dt, out=result[1:])
        return result
    if np.shares_memory(arr, result):
        tmp = np.empty((n,), dtype=out_dt)
        tmp[0] = 0
        if n > 1:
            np.cumsum(arr[:-1], dtype=out_dt, out=tmp[1:])
        result[:] = tmp
    else:
        result[0] = 0
        if n > 1:
            np.cumsum(arr[:-1], dtype=out_dt, out=result[1:])
    return result


# }}}


# {{{ 2. Typed Stream Compaction: compact_indices & compact


def _cl_compact_indices_kernel(context: Any, idx_dtype: np.dtype) -> Any:
    ctype = _cl_dtype_ctype(idx_dtype)

    def _source() -> str:
        return f"""
__kernel void loopty_compact_indices(
    __global const int *flags,
    long flags_off,
    __global const int *offsets,
    long offsets_off,
    __global {ctype} *out,
    long out_off,
    long n
) {{
    long i = (long)get_global_id(0);
    if (i < n && flags[flags_off + i] != 0) {{
        long pos = (long)offsets[offsets_off + i];
        out[out_off + pos] = ({ctype})i;
    }}
}}
"""

    return _get_cl_kernel(
        context,
        ("compact_indices", np.dtype(idx_dtype)),
        _source,
        "loopty_compact_indices",
    )


def _compact_indices_opencl_from_mask(
    mask: Any,
    *,
    dtype: np.dtype,
    queue: Any,
    wait_for: Any,
) -> tuple[Any, int, Any]:
    """Return ``(indices_dev, count_m, event)`` from a 1-D device mask."""
    import pyopencl.array as cla

    n = int(mask.shape[0])
    idx_dt = np.dtype(dtype)
    if n == 0:
        return cla.empty(queue, (0,), idx_dt), 0, None

    mask_c, cur_wait = _ensure_contiguous_device(
        mask, queue, _collect_wait(wait_for, mask)
    )
    schedules = _get_loopty_schedules()
    flags = cla.empty(queue, (n,), np.int32)
    ev_flags = schedules["mask_to_int32"].launch(
        queue,
        mask_c,
        flags,
        wait_for=cur_wait,
        auto_events=False,
    )
    offsets, ev_scan = _scan_sum_opencl_impl(
        flags,
        exclusive=True,
        with_total=True,
        out=None,
        queue=queue,
        wait_for=[ev_flags],
    )
    if ev_scan is not None:
        ev_scan.wait()
    # Read back ONLY the single scalar total count m (4 bytes).
    m = int(offsets[n : n + 1].get(queue=queue)[0])
    if m == 0:
        return cla.empty(queue, (0,), idx_dt), 0, ev_scan

    out = cla.empty(queue, (m,), idx_dt)
    knl = _cl_compact_indices_kernel(queue.context, idx_dt)
    ev_scatter = knl(
        queue,
        (n,),
        None,
        flags.base_data,
        _elem_offset(flags),
        offsets.base_data,
        _elem_offset(offsets),
        out.base_data,
        _elem_offset(out),
        np.int64(n),
        wait_for=[ev_scan] if ev_scan is not None else None,
    )
    return out, m, ev_scatter


def compact_indices(
    mask: Any,
    *,
    dtype: Any = np.int32,
    queue: Any = None,
    wait_for: Any = None,
) -> Any:
    """Return the compacted indices ``i`` where ``mask[i] != 0``.

    Device-resident equivalent of ``np.nonzero(mask)[0]``: runs a parallel
    prefix sum on device, downloads only the single scalar output length ``m``,
    and scatters matching indices on device.
    """
    if not _is_array(mask):
        raise TypeError(
            f"compact_indices expects a numpy.ndarray or pyopencl.array.Array, "
            f"got {type(mask).__name__}"
        )
    if len(mask.shape) != 1:
        raise ValueError(
            f"compact_indices expects a 1-D mask, got shape {tuple(mask.shape)}"
        )
    idx_dt = np.dtype(dtype)
    if idx_dt.kind not in "iu":
        raise TypeError(f"compact_indices dtype must be integer, got {idx_dt}")

    if on_a_device(mask):
        q = _resolve_queue(mask, queue)
        out, _m, ev = _compact_indices_opencl_from_mask(
            mask, dtype=idx_dt, queue=q, wait_for=wait_for
        )
        _record_event(ev, out)
        return out

    _set_last_event(None)
    return np.flatnonzero(mask).astype(idx_dt, copy=False)


def compact(
    values: Any,
    mask: Any,
    *,
    queue: Any = None,
    wait_for: Any = None,
) -> Any:
    """Stream-compact a 1-D ``(n,)`` or 2-D ``(n, k)`` array by a 1-D ``mask``.

    Computes the exclusive prefix sum of ``mask != 0`` via :func:`scan_sum`,
    reads only the single scalar output count ``m``, allocates an exact-sized
    output of shape ``(m,)`` or ``(m, k)``, and populates it via a verified
    Loopty ``@kernel`` gather.
    """
    if not _is_array(values) or not _is_array(mask):
        raise TypeError("compact expects numpy.ndarray or pyopencl.array.Array inputs")
    if on_a_device(values) != on_a_device(mask):
        raise TypeError("compact 'values' and 'mask' must be on the same backend")
    if len(values.shape) not in (1, 2):
        raise ValueError(
            f"compact expects 1-D or 2-D values, got shape {tuple(values.shape)}"
        )
    if len(mask.shape) != 1:
        raise ValueError(f"compact expects a 1-D mask, got shape {tuple(mask.shape)}")
    n = int(values.shape[0])
    if int(mask.shape[0]) != n:
        raise ValueError(
            f"compact length mismatch: values has {n} rows, "
            f"mask has {int(mask.shape[0])}"
        )

    if on_a_device(values):
        import pyopencl.array as cla

        q = _resolve_queue(values, queue)
        val_dt = np.dtype(values.dtype)
        tail_shape = tuple(int(s) for s in values.shape[1:])
        if n == 0:
            out = cla.empty(q, (0, *tail_shape), val_dt)
            _record_event(None, out)
            return out

        idx_d, m, ev_idx = _compact_indices_opencl_from_mask(
            mask, dtype=np.dtype(np.int32), queue=q, wait_for=wait_for
        )
        if m == 0:
            out = cla.empty(q, (0, *tail_shape), val_dt)
            _record_event(ev_idx, out)
            return out

        val_c, val_wait = _ensure_contiguous_device(
            values, q, _collect_wait(wait_for, values)
        )
        if tail_shape and tail_shape[0] == 0:
            out = cla.empty(q, (m, 0), val_dt)
            _record_event(ev_idx, out)
            return out

        if m == n:
            if val_wait:
                for ev in val_wait:
                    ev.wait()
            out = val_c.copy(queue=q)
            evs = getattr(out, "events", None)
            ev_out = evs[-1] if evs else ev_idx
            _record_event(ev_out, out)
            return out

        out = cla.empty(q, (m, *tail_shape), val_dt)
        schedules = _get_loopty_schedules()
        gather_wait = _dedup_events([*(val_wait or ()), ev_idx])
        if len(values.shape) == 1:
            ev_g = schedules["gather_1d"].launch(
                q, val_c, idx_d, out, wait_for=gather_wait, auto_events=False
            )
        else:
            ev_g = schedules["gather_2d"].launch(
                q, val_c, idx_d, out, wait_for=gather_wait, auto_events=False
            )
        _record_event(ev_g, out)
        return out

    # Host NumPy path
    _set_last_event(None)
    bool_mask = np.asarray(mask, dtype=bool)
    return np.ascontiguousarray(values[bool_mask])


# }}}


# {{{ 3. Parallel CSR Binning: csr_bin


def _cl_csr_atomic_scatter_kernel(
    context: Any,
    bin_dtype: np.dtype,
    cursor_dtype: np.dtype,
    perm_dtype: np.dtype,
) -> Any:
    bin_ct = _cl_dtype_ctype(bin_dtype)
    perm_ct = _cl_dtype_ctype(perm_dtype)
    is_64_cursor = np.dtype(cursor_dtype) == np.dtype(np.int64)
    if is_64_cursor:
        header = "#pragma OPENCL EXTENSION cl_khr_int64_base_atomics : enable\n"
        cur_ct = "long"
        atom_fn = "atom_add"
        one_lit = "1L"
    else:
        header = ""
        cur_ct = "int"
        atom_fn = "atomic_add"
        one_lit = "1"

    def _source() -> str:
        return f"""{header}
__kernel void loopty_csr_atomic_scatter(
    __global const {bin_ct} *bin_ids,
    long bin_off,
    __global {cur_ct} *cursors,
    long cur_off,
    __global {perm_ct} *perm,
    long perm_off,
    long n
) {{
    long i = (long)get_global_id(0);
    if (i < n) {{
        long b = (long)bin_ids[bin_off + i];
        long slot = (long){atom_fn}(&cursors[cur_off + b], {one_lit});
        perm[perm_off + slot] = ({perm_ct})i;
    }}
}}
"""

    return _get_cl_kernel(
        context,
        (
            "csr_atomic_scatter",
            np.dtype(bin_dtype),
            np.dtype(cursor_dtype),
            np.dtype(perm_dtype),
        ),
        _source,
        "loopty_csr_atomic_scatter",
    )


def _cl_check_bin_bounds(
    queue: Any, bin_ids: Any, n_bins: int, wait_for: Any = None
) -> None:
    """Validate ``0 <= bin_ids[i] < n_bins`` on device for non-int32 bin_ids."""
    from pyopencl.reduction import ReductionKernel

    bin_dt = np.dtype(bin_ids.dtype)
    bin_ct = _cl_dtype_ctype(bin_dt)
    key = ("check_bin_bounds", bin_dt)
    with _CL_CACHE_LOCK:
        bucket = _CL_CACHE.get(queue.context)
        if bucket is None:
            bucket = {}
            _CL_CACHE[queue.context] = bucket
        red = bucket.get(key)
    if red is None:
        inner_ctx = _inner_context(queue.context)
        # Signed vs unsigned comparison avoids compiler warnings on unsigned < 0.
        cond = (
            "(x[i] >= (ulong)nb)" if bin_dt.kind == "u" else "(x[i] < 0 || x[i] >= nb)"
        )
        red = ReductionKernel(
            inner_ctx,
            np.int64,
            neutral="0",
            reduce_expr="a + b",
            map_expr=f"({cond}) ? 1L : 0L",
            arguments=f"__global const {bin_ct} *x, long nb",
            name="loopty_check_bin_bounds",
        )
        with _CL_CACHE_LOCK:
            bucket = _CL_CACHE.get(queue.context)
            if bucket is None:
                bucket = {}
                _CL_CACHE[queue.context] = bucket
            red = bucket.setdefault(key, red)
    bad = int(
        red(bin_ids, np.int64(n_bins), queue=queue, wait_for=wait_for).get(queue=queue)
    )
    if bad > 0:
        raise ValueError(f"csr_bin found {bad} bin_id(s) outside [0, {n_bins})")


def csr_bin(
    bin_ids: Any,
    n_bins: int,
    *,
    values: Any = None,
    stable: bool = False,
    as_rows: bool = False,
    offsets_dtype: Any = np.int32,
    queue: Any = None,
    wait_for: Any = None,
) -> Any:
    """Group elements into a CSR structure indexed by ``bin_ids``.

    Given 1-D ``bin_ids`` of length ``n`` with ``0 <= bin_ids[i] < n_bins``:

    * Builds CSR ``offsets`` of length ``n_bins + 1`` with ``offsets[0] == 0``
      and ``offsets[n_bins] == n``.
    * Groups either element indices ``0..n-1`` (when ``values is None``) or
      ``values`` into ``data`` so bin ``b`` occupies
      ``data[offsets[b]:offsets[b + 1]]``.
    * When ``stable=True``, elements inside each bin preserve their original
      input order (using stable parallel radix sort on OpenCL).
    * When ``as_rows=True``, returns :class:`loopty.Rows(data, offsets=offsets)`
      instead of ``(offsets, data)``.
    """
    if not _is_array(bin_ids):
        raise TypeError(
            f"csr_bin expects a numpy.ndarray or pyopencl.array.Array for bin_ids, "
            f"got {type(bin_ids).__name__}"
        )
    if len(bin_ids.shape) != 1:
        raise ValueError(
            f"csr_bin expects 1-D bin_ids, got shape {tuple(bin_ids.shape)}"
        )
    if np.dtype(bin_ids.dtype).kind not in "iu":
        raise TypeError(
            f"csr_bin bin_ids must have an integer dtype, got {bin_ids.dtype}"
        )
    if (
        not isinstance(n_bins, int | np.integer)
        or isinstance(n_bins, bool)
        or n_bins < 0
    ):
        raise ValueError(
            f"csr_bin n_bins must be a non-negative integer, got {n_bins!r}"
        )
    n_bins = int(n_bins)

    off_dt = np.dtype(offsets_dtype)
    if off_dt not in (np.dtype(np.int32), np.dtype(np.int64)):
        raise TypeError(f"csr_bin offsets_dtype must be int32 or int64, got {off_dt}")

    n = int(bin_ids.shape[0])
    if n > 0 and n_bins == 0:
        raise ValueError("csr_bin requires n_bins > 0 when bin_ids is non-empty")

    is_dev = on_a_device(bin_ids)
    if values is not None:
        if not _is_array(values) or on_a_device(values) != is_dev:
            raise TypeError(
                "csr_bin 'values' must be on the same backend (host/device) "
                "as 'bin_ids'"
            )
        if int(values.shape[0]) != n:
            raise ValueError(
                f"csr_bin length mismatch: bin_ids has {n} entries, values has "
                f"{int(values.shape[0])}"
            )
        if as_rows and len(values.shape) != 1:
            raise ValueError(
                "csr_bin(as_rows=True) requires 1-D values, "
                f"got shape {tuple(values.shape)}"
            )
        if len(values.shape) not in (1, 2):
            raise ValueError(
                f"csr_bin supports 1-D or 2-D values, got shape {tuple(values.shape)}"
            )

    if is_dev:
        import pyopencl.array as cla

        q = _resolve_queue(bin_ids, queue)
        if n == 0:
            offsets = cla.zeros(q, (n_bins + 1,), off_dt)
            evs = getattr(offsets, "events", None)
            ev0 = evs[-1] if evs else None
            if values is not None:
                data = cla.empty(q, (0, *values.shape[1:]), values.dtype)
            else:
                data = cla.empty(q, (0,), off_dt)
            _record_event(ev0, offsets, data)
            return Rows(data, offsets=offsets) if as_rows else (offsets, data)

        bids_c, cur_wait = _ensure_contiguous_device(
            bin_ids, q, _collect_wait(wait_for, bin_ids)
        )
        # Histogram counts via verified Loopty @kernel (Schedule.atomic).
        if np.dtype(bids_c.dtype) == np.dtype(np.int32):
            bids_i32 = bids_c
        else:
            _cl_check_bin_bounds(q, bids_c, n_bins, wait_for=cur_wait)
            if cur_wait:
                for ev in cur_wait:
                    ev.wait()
            bids_i32 = bids_c.astype(np.int32, queue=q)
            cur_wait = _collect_wait(None, bids_i32)

        counts = cla.zeros(q, (n_bins,), off_dt)
        cnt_wait = _collect_wait(cur_wait, counts)
        schedules = _get_loopty_schedules()
        ev_hist = schedules["hist_counts"].launch(
            q, bids_i32, counts, wait_for=cnt_wait, auto_events=False
        )
        offsets, ev_scan = _scan_sum_opencl_impl(
            counts,
            exclusive=True,
            with_total=True,
            out=None,
            queue=q,
            wait_for=[ev_hist],
        )

        if stable:
            bits_needed = max(1, (n_bins - 1).bit_length())
            if values is None:
                _sorted_k, perm_raw = radix_sort_pairs(
                    bids_i32,
                    values=None,
                    bits=bits_needed,
                    return_perm=True,
                    queue=q,
                    wait_for=[ev_scan] if ev_scan is not None else None,
                )
                if np.dtype(perm_raw.dtype) != off_dt:
                    ev_r = last_event()
                    if ev_r is not None:
                        ev_r.wait()
                    data = perm_raw.astype(off_dt, queue=q)
                    evs = getattr(data, "events", None)
                    final_ev = evs[-1] if evs else ev_r
                else:
                    data = perm_raw
                    final_ev = last_event()
            else:
                _sorted_k, data = radix_sort_pairs(
                    bids_i32,
                    values=values,
                    bits=bits_needed,
                    return_perm=False,
                    queue=q,
                    wait_for=[ev_scan] if ev_scan is not None else None,
                )
                final_ev = last_event()
            _record_event(final_ev, offsets, data)
            return Rows(data, offsets=offsets) if as_rows else (offsets, data)

        # Unstable fast path: atomic cursor scatter on device.
        if ev_scan is not None:
            ev_scan.wait()
        use_i32_cursor = off_dt == np.dtype(np.int32) or (
            n <= 0x7FFFFFFF
            and "cl_khr_int64_base_atomics" not in getattr(q.device, "extensions", "")
        )
        cursor_dt = np.dtype(np.int32) if use_i32_cursor else np.dtype(np.int64)
        cursors = (
            offsets[:n_bins].astype(cursor_dt, queue=q)
            if off_dt != cursor_dt
            else offsets[:n_bins].copy(queue=q)
        )
        perm_dt = np.dtype(np.int32) if values is not None else off_dt
        perm = cla.empty(q, (n,), perm_dt)
        scatter_knl = _cl_csr_atomic_scatter_kernel(
            q.context, np.dtype(bids_i32.dtype), cursor_dt, perm_dt
        )
        ev_scatter = scatter_knl(
            q,
            (n,),
            None,
            bids_i32.base_data,
            _elem_offset(bids_i32),
            cursors.base_data,
            _elem_offset(cursors),
            perm.base_data,
            _elem_offset(perm),
            np.int64(n),
            wait_for=_collect_wait(None, cursors),
        )
        if values is None:
            _record_event(ev_scatter, offsets, perm)
            return Rows(perm, offsets=offsets) if as_rows else (offsets, perm)

        val_c, val_wait = _ensure_contiguous_device(
            values, q, _collect_wait(wait_for, values)
        )
        tail_shape = tuple(int(s) for s in val_c.shape[1:])
        data = cla.empty(q, (n, *tail_shape), val_c.dtype)
        if tail_shape and tail_shape[0] == 0:
            _record_event(ev_scatter, offsets, data)
            return (offsets, data)
        gather_wait = _dedup_events([*(val_wait or ()), ev_scatter])
        if len(val_c.shape) == 1:
            ev_g = schedules["gather_1d"].launch(
                q, val_c, perm, data, wait_for=gather_wait, auto_events=False
            )
        else:
            ev_g = schedules["gather_2d"].launch(
                q, val_c, perm, data, wait_for=gather_wait, auto_events=False
            )
        _record_event(ev_g, offsets, data)
        return Rows(data, offsets=offsets) if as_rows else (offsets, data)

    # Host NumPy path
    _set_last_event(None)
    bids_np = np.asarray(bin_ids)
    if n > 0:
        min_b = int(bids_np.min())
        max_b = int(bids_np.max())
        if min_b < 0 or max_b >= n_bins:
            raise ValueError(
                f"csr_bin bin_ids out of range [0, {n_bins}): "
                f"found min={min_b}, max={max_b}"
            )
    counts_np = np.bincount(
        bids_np.astype(np.intp, copy=False), minlength=n_bins
    ).astype(off_dt, copy=False)
    offsets_np = scan_sum(counts_np, exclusive=True, with_total=True)
    if n == 0:
        if values is not None:
            data_np = np.empty((0, *values.shape[1:]), dtype=values.dtype)
        else:
            data_np = np.empty((0,), dtype=off_dt)
        return Rows(data_np, offsets=offsets_np) if as_rows else (offsets_np, data_np)

    perm_np = np.argsort(bids_np, kind="stable")
    if values is None:
        data_np = np.ascontiguousarray(perm_np.astype(off_dt, copy=False))
    else:
        data_np = np.ascontiguousarray(values[perm_np])
    return Rows(data_np, offsets=offsets_np) if as_rows else (offsets_np, data_np)


# }}}


# {{{ 4a. Portable Stable LSD Radix Sort: radix_sort_pairs


def _cl_radix_hist_kernel(context: Any, key_dtype: np.dtype) -> Any:
    key_ct = _cl_dtype_ctype(key_dtype)
    unsigned_ct = "ulong" if np.dtype(key_dtype).itemsize == 8 else "uint"

    def _source() -> str:
        return f"""
__kernel void loopty_radix_block_hist(
    __global const {key_ct} *keys,
    long keys_off,
    __global int *hist,
    long hist_off,
    long n,
    long n_blocks,
    int shift,
    int block_size
) {{
    long b = (long)get_global_id(0);
    if (b >= n_blocks) return;
    int cnt[{_RADIX_BUCKETS}];
    for (int d = 0; d < {_RADIX_BUCKETS}; ++d) cnt[d] = 0;
    long start = b * (long)block_size;
    long stop = start + (long)block_size;
    if (stop > n) stop = n;
    for (long i = start; i < stop; ++i) {{
        {unsigned_ct} k = ({unsigned_ct})keys[keys_off + i];
        int d = (int)((k >> shift) & ({_RADIX_BUCKETS - 1}));
        cnt[d] += 1;
    }}
    for (int d = 0; d < {_RADIX_BUCKETS}; ++d) {{
        hist[hist_off + (long)d * n_blocks + b] = cnt[d];
    }}
}}
"""

    return _get_cl_kernel(
        context,
        ("radix_block_hist", np.dtype(key_dtype)),
        _source,
        "loopty_radix_block_hist",
    )


def _cl_radix_scatter_kernel(
    context: Any, key_dtype: np.dtype, perm_dtype: np.dtype
) -> Any:
    key_ct = _cl_dtype_ctype(key_dtype)
    perm_ct = _cl_dtype_ctype(perm_dtype)
    unsigned_ct = "ulong" if np.dtype(key_dtype).itemsize == 8 else "uint"

    def _source() -> str:
        return f"""
__kernel void loopty_radix_block_scatter(
    __global const {key_ct} *src_keys,
    long src_keys_off,
    __global const {perm_ct} *src_perm,
    long src_perm_off,
    __global const int *offsets,
    long offsets_off,
    __global {key_ct} *dst_keys,
    long dst_keys_off,
    __global {perm_ct} *dst_perm,
    long dst_perm_off,
    long n,
    long n_blocks,
    int shift,
    int block_size,
    int track_perm
) {{
    long b = (long)get_global_id(0);
    if (b >= n_blocks) return;
    int pos[{_RADIX_BUCKETS}];
    for (int d = 0; d < {_RADIX_BUCKETS}; ++d) {{
        pos[d] = offsets[offsets_off + (long)d * n_blocks + b];
    }}
    long start = b * (long)block_size;
    long stop = start + (long)block_size;
    if (stop > n) stop = n;
    for (long i = start; i < stop; ++i) {{
        {key_ct} kv = src_keys[src_keys_off + i];
        {unsigned_ct} uk = ({unsigned_ct})kv;
        int d = (int)((uk >> shift) & ({_RADIX_BUCKETS - 1}));
        long dst = (long)pos[d];
        pos[d] += 1;
        dst_keys[dst_keys_off + dst] = kv;
        if (track_perm) {{
            dst_perm[dst_perm_off + dst] = src_perm[src_perm_off + i];
        }}
    }}
}}
"""

    return _get_cl_kernel(
        context,
        ("radix_block_scatter", np.dtype(key_dtype), np.dtype(perm_dtype)),
        _source,
        "loopty_radix_block_scatter",
    )


def radix_sort_pairs(
    keys: Any,
    values: Any = None,
    *,
    bits: int | None = None,
    return_perm: bool = False,
    queue: Any = None,
    wait_for: Any = None,
) -> Any:
    """Stable LSD radix sort for non-negative integer keys with optional values.

    Parameters
    ----------
    keys:
        1-D ``numpy.ndarray`` or ``pyopencl.array.Array`` of dtype
        ``int32``, ``int64``, ``uint32``, or ``uint64`` (non-negative values
        for signed dtypes).
    values:
        Optional 1-D or 2-D ``(n, k)`` payload array on the same backend.
    bits:
        Number of low-order key bits to sort by (defaults to 31/32 for 32-bit
        signed/unsigned keys and 63/64 for 64-bit signed/unsigned keys).
    return_perm:
        When ``True``, also return the stable sorting permutation ``perm``.
    queue, wait_for:
        Optional OpenCL queue and event dependencies.

    Returns
    -------
    * ``sorted_keys`` if ``values is None and not return_perm``.
    * ``(sorted_keys, perm)`` if ``values is None and return_perm``.
    * ``(sorted_keys, sorted_values)`` if ``values is not None and not return_perm``.
    * ``(sorted_keys, sorted_values, perm)`` if ``values is not None and return_perm``.
    """
    if not _is_array(keys):
        raise TypeError(
            f"radix_sort_pairs expects a numpy.ndarray or pyopencl.array.Array, "
            f"got {type(keys).__name__}"
        )
    if len(keys.shape) != 1:
        raise ValueError(
            f"radix_sort_pairs expects 1-D keys, got shape {tuple(keys.shape)}"
        )
    key_dt = np.dtype(keys.dtype)
    max_bits = _RADIX_KEY_MAX_BITS.get(key_dt)
    if max_bits is None:
        raise TypeError(
            f"radix_sort_pairs supports int32/int64/uint32/uint64 keys, got {key_dt}"
        )
    if bits is None:
        eff_bits = max_bits
    else:
        if not isinstance(bits, int | np.integer) or isinstance(bits, bool):
            raise TypeError(f"bits must be an integer, got {bits!r}")
        eff_bits = int(bits)
        if not 1 <= eff_bits <= max_bits:
            raise ValueError(
                f"bits must be in [1, {max_bits}] for {key_dt}, got {eff_bits}"
            )

    n = int(keys.shape[0])
    is_dev = on_a_device(keys)
    if values is not None:
        if not _is_array(values) or on_a_device(values) != is_dev:
            raise TypeError(
                "radix_sort_pairs 'values' must be on the same backend as 'keys'"
            )
        if len(values.shape) not in (1, 2):
            raise ValueError(
                "radix_sort_pairs supports 1-D or 2-D values, "
                f"got shape {tuple(values.shape)}"
            )
        if int(values.shape[0]) != n:
            raise ValueError(
                f"radix_sort_pairs length mismatch: keys has {n}, values has "
                f"{int(values.shape[0])}"
            )

    def _pack(sk: Any, sv: Any, perm: Any) -> Any:
        if values is not None and return_perm:
            return sk, sv, perm
        if values is not None:
            return sk, sv
        if return_perm:
            return sk, perm
        return sk

    if is_dev:
        import pyopencl.array as cla

        q = _resolve_queue(keys, queue)
        need_perm = values is not None or return_perm
        perm_dt = np.dtype(np.int32)

        if n == 0:
            sk = cla.empty(q, (0,), key_dt)
            sv = (
                cla.empty(q, (0, *values.shape[1:]), values.dtype)
                if values is not None
                else None
            )
            perm = cla.empty(q, (0,), perm_dt) if need_perm else None
            _record_event(None, sk, sv, perm)
            return _pack(sk, sv, perm)

        keys_c, cur_wait = _ensure_contiguous_device(
            keys, q, _collect_wait(wait_for, keys)
        )
        if n == 1:
            if cur_wait:
                for ev in cur_wait:
                    ev.wait()
            sk = keys_c.copy(queue=q)
            sv = None
            if values is not None:
                val_c, val_wait = _ensure_contiguous_device(
                    values, q, _collect_wait(wait_for, values)
                )
                if val_wait:
                    for ev in val_wait:
                        ev.wait()
                sv = val_c.copy(queue=q)
            perm = cla.zeros(q, (1,), perm_dt) if need_perm else None
            evs = getattr(sk, "events", None)
            ev_out = evs[-1] if evs else None
            _record_event(ev_out, sk, sv, perm)
            return _pack(sk, sv, perm)

        schedules = _get_loopty_schedules()
        block_size = _RADIX_BLOCK_SIZE
        n_blocks = (n + block_size - 1) // block_size
        hist = cla.empty(q, (_RADIX_BUCKETS * n_blocks,), np.int32)
        hist_knl = _cl_radix_hist_kernel(q.context, key_dt)
        scatter_knl = _cl_radix_scatter_kernel(q.context, key_dt, perm_dt)

        # Allocate ping-pong buffers; keep caller's keys unmodified.
        if cur_wait:
            for ev in cur_wait:
                ev.wait()
        src_keys = keys_c.copy(queue=q)
        dst_keys = cla.empty(q, (n,), key_dt)
        pass_wait = _collect_wait(None, src_keys)

        if need_perm:
            src_perm = cla.empty(q, (n,), perm_dt)
            dst_perm = cla.empty(q, (n,), perm_dt)
            ev_iota = schedules["iota"].launch(
                q, src_perm, wait_for=pass_wait, auto_events=False
            )
            pass_wait = _dedup_events([*(pass_wait or ()), ev_iota])
        else:
            # Dummy 1-element buffers (never read/written when track_perm == 0).
            src_perm = cla.empty(q, (1,), perm_dt)
            dst_perm = src_perm

        last_ev = None
        for shift in range(0, eff_bits, _RADIX_BITS):
            ev_h = hist_knl(
                q,
                (n_blocks,),
                None,
                src_keys.base_data,
                _elem_offset(src_keys),
                hist.base_data,
                _elem_offset(hist),
                np.int64(n),
                np.int64(n_blocks),
                np.int32(shift),
                np.int32(block_size),
                wait_for=pass_wait,
            )
            offs, ev_scan = _scan_sum_opencl_impl(
                hist,
                exclusive=True,
                with_total=False,
                out=None,
                queue=q,
                wait_for=[ev_h],
            )
            ev_sc = scatter_knl(
                q,
                (n_blocks,),
                None,
                src_keys.base_data,
                _elem_offset(src_keys),
                src_perm.base_data,
                _elem_offset(src_perm),
                offs.base_data,
                _elem_offset(offs),
                dst_keys.base_data,
                _elem_offset(dst_keys),
                dst_perm.base_data,
                _elem_offset(dst_perm),
                np.int64(n),
                np.int64(n_blocks),
                np.int32(shift),
                np.int32(block_size),
                np.int32(1 if need_perm else 0),
                wait_for=[ev_scan] if ev_scan is not None else [ev_h],
            )
            src_keys, dst_keys = dst_keys, src_keys
            if need_perm:
                src_perm, dst_perm = dst_perm, src_perm
            pass_wait = [ev_sc]
            last_ev = ev_sc

        sorted_values = None
        if values is not None:
            val_c, val_wait = _ensure_contiguous_device(
                values, q, _collect_wait(wait_for, values)
            )
            tail_shape = tuple(int(s) for s in val_c.shape[1:])
            sorted_values = cla.empty(q, (n, *tail_shape), val_c.dtype)
            if not (tail_shape and tail_shape[0] == 0):
                gather_wait = _dedup_events([*(val_wait or ()), last_ev])
                if len(val_c.shape) == 1:
                    last_ev = schedules["gather_1d"].launch(
                        q,
                        val_c,
                        src_perm,
                        sorted_values,
                        wait_for=gather_wait,
                        auto_events=False,
                    )
                else:
                    last_ev = schedules["gather_2d"].launch(
                        q,
                        val_c,
                        src_perm,
                        sorted_values,
                        wait_for=gather_wait,
                        auto_events=False,
                    )

        perm_out = src_perm if need_perm else None
        _record_event(last_ev, src_keys, sorted_values, perm_out)
        return _pack(src_keys, sorted_values, perm_out)

    # Host NumPy path
    _set_last_event(None)
    if n == 0:
        sk = np.empty((0,), dtype=key_dt)
        sv = (
            np.empty((0, *values.shape[1:]), dtype=values.dtype)
            if values is not None
            else None
        )
        perm = np.empty((0,), dtype=np.int32)
        return _pack(sk, sv, perm)

    keys_np = np.asarray(keys)
    # Round bit count up to full 4-bit radix passes for bit-exact parity with OpenCL.
    pass_bits = min(
        max_bits, ((eff_bits + _RADIX_BITS - 1) // _RADIX_BITS) * _RADIX_BITS
    )
    if pass_bits < max_bits:
        unsigned_dt = np.uint64 if key_dt.itemsize == 8 else np.uint32
        mask_val = (1 << pass_bits) - 1
        sort_keys = keys_np.view(unsigned_dt) & unsigned_dt(mask_val)
    else:
        sort_keys = keys_np
    perm_np = np.argsort(sort_keys, kind="stable")
    sk = np.ascontiguousarray(keys_np[perm_np])
    sv = np.ascontiguousarray(values[perm_np]) if values is not None else None
    perm_out = np.ascontiguousarray(perm_np.astype(np.int32, copy=False))
    return _pack(sk, sv, perm_out)


# }}}


# {{{ 4b. Unique on Sorted Arrays: unique_sorted


def unique_sorted(
    sorted_arr: Any,
    *,
    return_counts: bool = False,
    return_first: bool = False,
    queue: Any = None,
    wait_for: Any = None,
) -> Any:
    """Extract unique values from a sorted 1-D array on host or OpenCL device.

    Marks boundary positions (``i == 0 or arr[i] != arr[i - 1]``), compacts
    them via :func:`compact_indices`, gathers unique values via a verified
    Loopty ``@kernel``, and optionally computes run lengths (``counts``) and
    first-occurrence offsets (``first``) entirely on device.

    Returns
    -------
    * ``unique`` when both ``return_counts`` and ``return_first`` are ``False``.
    * ``(unique, counts)`` when only ``return_counts=True``.
    * ``(unique, first)`` when only ``return_first=True``.
    * ``(unique, counts, first)`` when both are ``True``.
    """
    if not _is_array(sorted_arr):
        raise TypeError(
            f"unique_sorted expects a numpy.ndarray or pyopencl.array.Array, "
            f"got {type(sorted_arr).__name__}"
        )
    if len(sorted_arr.shape) != 1:
        raise ValueError(
            f"unique_sorted expects a 1-D array, got shape {tuple(sorted_arr.shape)}"
        )

    n = int(sorted_arr.shape[0])
    idx_dt = np.dtype(np.int32)

    def _pack(u: Any, c: Any, f: Any) -> Any:
        if return_counts and return_first:
            return u, c, f
        if return_counts:
            return u, c
        if return_first:
            return u, f
        return u

    if on_a_device(sorted_arr):
        import pyopencl.array as cla

        q = _resolve_queue(sorted_arr, queue)
        if n == 0:
            u = cla.empty(q, (0,), sorted_arr.dtype)
            c = cla.empty(q, (0,), idx_dt) if return_counts else None
            f = cla.empty(q, (0,), idx_dt) if return_first else None
            _record_event(None, u, c, f)
            return _pack(u, c, f)

        arr_c, cur_wait = _ensure_contiguous_device(
            sorted_arr, q, _collect_wait(wait_for, sorted_arr)
        )
        schedules = _get_loopty_schedules()
        mask = cla.empty(q, (n,), np.int32)
        ev_mask = schedules["mark_unique_bounds"].launch(
            q, arr_c, mask, wait_for=cur_wait, auto_events=False
        )
        first, k, ev_idx = _compact_indices_opencl_from_mask(
            mask, dtype=idx_dt, queue=q, wait_for=[ev_mask]
        )
        unique_vals = cla.empty(q, (k,), arr_c.dtype)
        ev_u = schedules["gather_1d"].launch(
            q, arr_c, first, unique_vals, wait_for=[ev_idx], auto_events=False
        )
        counts = None
        final_ev = ev_u
        if return_counts:
            counts = cla.empty(q, (k,), idx_dt)
            final_ev = schedules["run_lengths"].launch(
                q,
                first,
                counts,
                np.int32(n),
                wait_for=_dedup_events([ev_idx, ev_u]),
                auto_events=False,
            )
        _record_event(final_ev, unique_vals, counts, first)
        return _pack(unique_vals, counts, first)

    # Host NumPy path
    _set_last_event(None)
    if n == 0:
        return _pack(
            np.empty((0,), dtype=sorted_arr.dtype),
            np.empty((0,), dtype=idx_dt),
            np.empty((0,), dtype=idx_dt),
        )
    arr_np = np.asarray(sorted_arr)
    mask_np = np.empty((n,), dtype=bool)
    mask_np[0] = True
    if n > 1:
        mask_np[1:] = arr_np[1:] != arr_np[:-1]
    first_np = np.flatnonzero(mask_np).astype(idx_dt, copy=False)
    unique_np = np.ascontiguousarray(arr_np[first_np])
    counts_np = None
    if return_counts:
        bounds = np.empty((len(first_np) + 1,), dtype=np.int64)
        bounds[:-1] = first_np
        bounds[-1] = n
        counts_np = np.diff(bounds).astype(idx_dt, copy=False)
    return _pack(unique_np, counts_np, first_np)


# }}}


# {{{ 4c. Parallel Binary Search: lower_bound


def _cl_lower_bound_kernel(
    context: Any, val_dtype: np.dtype, out_dtype: np.dtype
) -> Any:
    val_ct = _cl_dtype_ctype(val_dtype)
    out_ct = _cl_dtype_ctype(out_dtype)
    pragma = _fp64_pragma(val_dtype)

    def _source() -> str:
        return f"""{pragma}
__kernel void loopty_lower_bound(
    __global const {val_ct} *sorted_arr,
    long sorted_off,
    __global const {val_ct} *queries,
    long queries_off,
    __global {out_ct} *out,
    long out_off,
    long n,
    long m
) {{
    long q = (long)get_global_id(0);
    if (q >= m) return;
    {val_ct} target = queries[queries_off + q];
    long lo = 0;
    long hi = n;
    while (lo < hi) {{
        long mid = lo + ((hi - lo) >> 1);
        if (sorted_arr[sorted_off + mid] < target) {{
            lo = mid + 1;
        }} else {{
            hi = mid;
        }}
    }}
    out[out_off + q] = ({out_ct})lo;
}}
"""

    return _get_cl_kernel(
        context,
        ("lower_bound", np.dtype(val_dtype), np.dtype(out_dtype)),
        _source,
        "loopty_lower_bound",
    )


def lower_bound(
    sorted_arr: Any,
    queries: Any,
    *,
    dtype: Any = np.int64,
    queue: Any = None,
    wait_for: Any = None,
) -> Any:
    """Parallel ``O(log n)`` binary search matching ``np.searchsorted(..., 'left')``.

    For each query ``q`` in ``queries``, returns the smallest index
    ``0 <= idx <= len(sorted_arr)`` such that ``sorted_arr[idx] >= q`` (or
    ``len(sorted_arr)`` if all elements are strictly less than ``q``).
    """
    if not _is_array(sorted_arr) or not _is_array(queries):
        raise TypeError(
            "lower_bound expects numpy.ndarray or pyopencl.array.Array inputs"
        )
    if on_a_device(sorted_arr) != on_a_device(queries):
        raise TypeError(
            "lower_bound 'sorted_arr' and 'queries' must be on the same backend"
        )
    if len(sorted_arr.shape) != 1 or len(queries.shape) != 1:
        raise ValueError(
            f"lower_bound expects 1-D arrays, got shapes {tuple(sorted_arr.shape)} "
            f"and {tuple(queries.shape)}"
        )
    out_dt = np.dtype(dtype)
    if out_dt not in (np.dtype(np.int32), np.dtype(np.int64)):
        raise TypeError(f"lower_bound dtype must be int32 or int64, got {out_dt}")

    n = int(sorted_arr.shape[0])
    m = int(queries.shape[0])

    if on_a_device(sorted_arr):
        import pyopencl.array as cla

        q = _resolve_queue(sorted_arr, queue)
        if m == 0:
            out = cla.empty(q, (0,), out_dt)
            _record_event(None, out)
            return out
        if n == 0:
            out = cla.zeros(q, (m,), out_dt)
            evs = getattr(out, "events", None)
            ev0 = evs[-1] if evs else None
            _record_event(ev0, out)
            return out

        common_dt = np.result_type(sorted_arr.dtype, queries.dtype)
        cur_wait = _collect_wait(wait_for, sorted_arr, queries)
        if np.dtype(sorted_arr.dtype) != common_dt:
            if cur_wait:
                for ev in cur_wait:
                    ev.wait()
            s_arr = sorted_arr.astype(common_dt, queue=q)
            cur_wait = _collect_wait(None, s_arr, queries)
        else:
            s_arr, cur_wait = _ensure_contiguous_device(sorted_arr, q, cur_wait)

        if np.dtype(queries.dtype) != common_dt:
            if cur_wait:
                for ev in cur_wait:
                    ev.wait()
            q_arr = queries.astype(common_dt, queue=q)
            cur_wait = _collect_wait(None, s_arr, q_arr)
        else:
            q_arr, cur_wait = _ensure_contiguous_device(queries, q, cur_wait)

        out = cla.empty(q, (m,), out_dt)
        knl = _cl_lower_bound_kernel(q.context, common_dt, out_dt)
        ev = knl(
            q,
            (m,),
            None,
            s_arr.base_data,
            _elem_offset(s_arr),
            q_arr.base_data,
            _elem_offset(q_arr),
            out.base_data,
            _elem_offset(out),
            np.int64(n),
            np.int64(m),
            wait_for=cur_wait,
        )
        _record_event(ev, out)
        return out

    # Host NumPy path
    _set_last_event(None)
    if m == 0:
        return np.empty((0,), dtype=out_dt)
    if n == 0:
        return np.zeros((m,), dtype=out_dt)
    return np.searchsorted(sorted_arr, queries, side="left").astype(out_dt, copy=False)


# }}}


# {{{ 4d. Per-Row Parallel Segmented Sort: segmented_sort


def _cl_segmented_sort_kernel(
    context: Any, val_dtype: np.dtype, off_dtype: np.dtype
) -> Any:
    val_ct = _cl_dtype_ctype(val_dtype)
    off_ct = _cl_dtype_ctype(off_dtype)
    pragma = _fp64_pragma(val_dtype)

    def _source() -> str:
        return f"""{pragma}
__kernel void loopty_segmented_sort(
    __global {val_ct} *vals,
    long vals_off,
    __global const {off_ct} *offsets,
    long offsets_off,
    long nrows
) {{
    long r = (long)get_global_id(0);
    if (r >= nrows) return;
    long start = (long)offsets[offsets_off + r];
    long stop = (long)offsets[offsets_off + r + 1];
    long len = stop - start;
    if (len <= 1) return;
    __global {val_ct} *row = vals + vals_off + start;
    if (len <= 32) {{
        for (long i = 1; i < len; ++i) {{
            {val_ct} key = row[i];
            long j = i - 1;
            while (j >= 0 && row[j] > key) {{
                row[j + 1] = row[j];
                j -= 1;
            }}
            row[j + 1] = key;
        }}
        return;
    }}
    /* Shell sort with Knuth gaps (h = 3*h + 1) for medium/large rows */
    long gap = 1;
    while (gap < len / 3) {{
        gap = 3 * gap + 1;
    }}
    while (gap >= 1) {{
        for (long i = gap; i < len; ++i) {{
            {val_ct} key = row[i];
            long j = i;
            while (j >= gap && row[j - gap] > key) {{
                row[j] = row[j - gap];
                j -= gap;
            }}
            row[j] = key;
        }}
        gap /= 3;
    }}
}}
"""

    return _get_cl_kernel(
        context,
        ("segmented_sort", np.dtype(val_dtype), np.dtype(off_dtype)),
        _source,
        "loopty_segmented_sort",
    )


def segmented_sort(
    rows_or_values: Any,
    offsets: Any = None,
    *,
    inplace: bool = False,
    queue: Any = None,
    wait_for: Any = None,
) -> Any:
    """Sort each variable-length CSR row in parallel.

    Accepts either:

    * ``segmented_sort(rows)`` where ``rows`` is a :class:`loopty.Rows` object
      (returns a :class:`loopty.Rows` object), or
    * ``segmented_sort(values, offsets)`` where ``values`` is a 1-D array and
      ``offsets`` is a 1-D integer array of length ``nrows + 1`` (returns the
      sorted 1-D ``values`` array).

    Handles empty rows (``offsets[r] == offsets[r + 1]``), singleton rows,
    small rows (insertion sort), and larger rows (Shell sort) entirely on
    device with one work-item per row.
    """
    is_rows = isinstance(rows_or_values, Rows)
    if is_rows:
        if offsets is not None:
            raise TypeError(
                "segmented_sort takes either a Rows object or (values, offsets), "
                "not both"
            )
        values = rows_or_values.values
        offs = rows_or_values.offsets
    else:
        if offsets is None:
            raise TypeError(
                "segmented_sort requires offsets when passed a flat values array"
            )
        values = rows_or_values
        offs = offsets

    if not _is_array(values) or not _is_array(offs):
        raise TypeError(
            "segmented_sort expects numpy.ndarray, pyopencl.array.Array, or loopty.Rows"
        )
    if on_a_device(values) != on_a_device(offs):
        raise TypeError(
            "segmented_sort 'values' and 'offsets' must be on the same backend"
        )
    if len(values.shape) != 1 or len(offs.shape) != 1:
        raise ValueError(
            f"segmented_sort expects 1-D values and offsets, got shapes "
            f"{tuple(values.shape)} and {tuple(offs.shape)}"
        )
    if int(offs.shape[0]) < 1:
        raise ValueError("segmented_sort offsets must have at least one entry")
    if np.dtype(offs.dtype).kind not in "iu":
        raise TypeError(
            f"segmented_sort offsets must have an integer dtype, got {offs.dtype}"
        )

    nrows = int(offs.shape[0]) - 1
    nvals = int(values.shape[0])

    if on_a_device(values):
        q = _resolve_queue(values, queue)
        cur_wait = _collect_wait(wait_for, values, offs)
        if inplace:
            if not values.flags.c_contiguous:
                raise ValueError(
                    "segmented_sort(inplace=True) requires contiguous values"
                )
            out_vals = values
        else:
            val_c, cur_wait = _ensure_contiguous_device(values, q, cur_wait)
            if cur_wait:
                for ev in cur_wait:
                    ev.wait()
            out_vals = val_c.copy(queue=q)
            cur_wait = _collect_wait(None, out_vals, offs)

        if nrows == 0 or nvals <= 1:
            evs = getattr(out_vals, "events", None)
            ev_out = evs[-1] if evs else None
            _record_event(ev_out, out_vals)
            if is_rows:
                return rows_or_values if inplace else Rows(out_vals, offsets=offs)
            return out_vals

        offs_c, cur_wait = _ensure_contiguous_device(offs, q, cur_wait)
        knl = _cl_segmented_sort_kernel(
            q.context, np.dtype(out_vals.dtype), np.dtype(offs_c.dtype)
        )
        ev = knl(
            q,
            (nrows,),
            None,
            out_vals.base_data,
            _elem_offset(out_vals),
            offs_c.base_data,
            _elem_offset(offs_c),
            np.int64(nrows),
            wait_for=cur_wait,
        )
        _record_event(ev, out_vals)
        if is_rows:
            return rows_or_values if inplace else Rows(out_vals, offsets=offs)
        return out_vals

    # Host NumPy path
    _set_last_event(None)
    out_vals = values if inplace else np.array(values, copy=True)
    offs_np = np.asarray(offs)
    if nrows > 0 and nvals > 1:
        for r in range(nrows):
            start = int(offs_np[r])
            stop = int(offs_np[r + 1])
            if stop - start > 1:
                out_vals[start:stop].sort()
    if is_rows:
        return rows_or_values if inplace else Rows(out_vals, offsets=offs)
    return out_vals


# }}}
