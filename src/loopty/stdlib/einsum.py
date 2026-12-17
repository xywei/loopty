"""Verified fused N-D separable tensor contraction generator for Loopty.

Provides:

* :func:`make_separable_contract_kernel` — cached polymorphic ``@kernel`` /
  ``@program`` definitions for 1D, 2D, and 3D batched separable tensor
  contractions supporting ``float32``, ``float64``, ``complex64``,
  ``complex128``, and mixed real/complex contractions (e.g. real charges
  contracted with complex plane-wave exponentials, or complex plane waves
  contracted with real interpolation matrices).
* :func:`schedule_separable_contract` — portable scheduler selecting a single
  verified fused ``__local`` OpenCL kernel (via :meth:`Schedule.fuse_stages`
  and :meth:`Schedule.alias_scratchpads`) when intermediates fit within the
  device's local-memory budget, an automatic multi-phase :class:`LaunchPlan`
  fallback when modes exceed the budget, and cache-local OpenMP/private
  schedules on CPUs.
* :func:`contract_nd` — high-level convenience entry point supporting batched
  or unbatched NumPy and PyOpenCL arrays, ``None`` identity axes, ``axes=``,
  in-place ``out=`` / ``accumulate=True``, and weakly context-keyed compiled
  schedule caching.
* :func:`einsum_contract` — string-spec separable einsum front-end (e.g.
  ``"bijk,pi,qj,rk->bpqr"``, ``"bij,pi,qj->bpq"``) dispatching to
  :func:`contract_nd`.

This module imports neither ``loopy``, ``islpy``, nor ``pyopencl`` at module
import time, preserving Loopty's fast lazy startup.
"""

from __future__ import annotations

import math
import threading
import weakref
from collections.abc import Sequence
from typing import Any

import numpy as np

__all__ = [
    "contract_nd",
    "einsum_contract",
    "make_separable_contract_kernel",
    "schedule_separable_contract",
]

#: Default upper bound (bytes) on fused ``__local`` / private scratchpads so
#: GPU occupancy stays high across devices and CPU L1/stack stays bounded.
_DEFAULT_LOCAL_MEM_CAP = 32 * 1024

#: Portable upper bound on fused work-group size for good occupancy.
_DEFAULT_GPU_MAX_WG = 256

_TEMPLATE_LOCK = threading.RLock()
_TEMPLATES: dict[str, Any] | None = None
_KERNEL_CACHE: dict[tuple[int, bool], Any] = {}
_AXIS_KERNEL_CACHE: dict[bool, Any] = {}

_COMPILED_LOCK = threading.RLock()
_HOST_COMPILED_CACHE: dict[tuple[Any, ...], Any] = {}
_OCL_COMPILED_CACHE: weakref.WeakKeyDictionary[Any, dict[tuple[Any, ...], Any]] = (
    weakref.WeakKeyDictionary()
)


def _prev_pow2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n.bit_length() - 1)


def _ensure_templates() -> dict[str, Any]:
    """Lazily import polymorphic Loopty kernel/program templates once."""
    global _TEMPLATES
    if _TEMPLATES is not None:
        return _TEMPLATES
    with _TEMPLATE_LOCK:
        if _TEMPLATES is not None:
            return _TEMPLATES

        from loopty.stdlib import _einsum_kernels as ek

        _TEMPLATES = {
            "TX": ek.TX,
            "TF": ek.TF,
            "TOUT": ek.TOUT,
            "contract_1d": ek.contract_1d,
            "contract_2d": ek.contract_2d,
            "contract_3d": ek.contract_3d,
            "contract_axis_3d": ek.contract_axis_3d,
        }
        return _TEMPLATES


def make_separable_contract_kernel(ndim: int, *, accumulate: bool = False) -> Any:
    """Return a cached polymorphic Loopty ``@kernel``/``@program`` for N-D contraction.

    Parameters
    ----------
    ndim:
        Spatial contraction rank (``1``, ``2``, or ``3``).
    accumulate:
        When ``True``, adds the contraction result into ``out`` (``+=``)
        instead of overwriting (``=``).

    Returns
    -------
    Kernel or Program
        Polymorphic over ``TX`` (input ``x`` dtype), ``TF`` (factor matrices
        dtype), ``TOUT`` (intermediate/output dtype), and ``Const[int]`` mode
        extents ``n0..n_{d-1}``, ``m0..m_{d-1}``.
    """
    if isinstance(ndim, bool) or not isinstance(ndim, int) or ndim not in (1, 2, 3):
        raise ValueError(f"ndim must be 1, 2, or 3, got {ndim!r}")
    acc = bool(accumulate)
    key = (ndim, acc)
    with _TEMPLATE_LOCK:
        cached = _KERNEL_CACHE.get(key)
        if cached is not None:
            return cached
        templates = _ensure_templates()
        base = templates[f"contract_{ndim}d"]
        specialized = base.specialize(accumulate=acc)
        _KERNEL_CACHE[key] = specialized
        return specialized


def _get_axis_kernel(accumulate: bool) -> Any:
    acc = bool(accumulate)
    with _TEMPLATE_LOCK:
        cached = _AXIS_KERNEL_CACHE.get(acc)
        if cached is not None:
            return cached
        templates = _ensure_templates()
        spec = templates["contract_axis_3d"].specialize(accumulate=acc)
        _AXIS_KERNEL_CACHE[acc] = spec
        return spec


def _extract_device(obj: Any) -> Any:
    if obj is None or isinstance(obj, str):
        return None
    if hasattr(obj, "device"):
        return obj.device
    if hasattr(obj, "devices"):
        devs = obj.devices
        return devs[0] if devs else None
    if any(
        hasattr(obj, attr)
        for attr in ("max_work_group_size", "local_mem_size", "type")
    ):
        return obj
    return None


def _is_cl_gpu(cl_device: Any) -> bool:
    if cl_device is None:
        return False
    dev_type = getattr(cl_device, "type", 0)
    return isinstance(dev_type, int) and bool(dev_type & 4)


def _is_cl_cpu(cl_device: Any) -> bool:
    if cl_device is None:
        return False
    dev_type = getattr(cl_device, "type", 0)
    return isinstance(dev_type, int) and bool(dev_type & 2) and not bool(dev_type & 4)


def _device_wg_limits(cl_device: Any) -> tuple[int, int, int]:
    """Return ``(max_wg, max_l0, max_l1)`` clamped to portable GPU occupancy."""
    if cl_device is None:
        return (_DEFAULT_GPU_MAX_WG, _DEFAULT_GPU_MAX_WG, _DEFAULT_GPU_MAX_WG)
    raw_wg = getattr(cl_device, "max_work_group_size", None)
    dev_max_wg = (
        int(raw_wg)
        if isinstance(raw_wg, int) and not isinstance(raw_wg, bool) and raw_wg >= 1
        else _DEFAULT_GPU_MAX_WG
    )
    max_wg = min(_DEFAULT_GPU_MAX_WG, dev_max_wg)
    max_l0 = max_wg
    max_l1 = max_wg
    raw_items = getattr(cl_device, "max_work_item_sizes", None)
    if isinstance(raw_items, Sequence) and not isinstance(raw_items, str | bytes):
        if len(raw_items) >= 1 and isinstance(raw_items[0], int) and raw_items[0] >= 1:
            max_l0 = min(max_wg, int(raw_items[0]))
        if len(raw_items) >= 2 and isinstance(raw_items[1], int) and raw_items[1] >= 1:
            max_l1 = min(max_wg, int(raw_items[1]))
        elif len(raw_items) == 1:
            max_l1 = 1
    return (max_wg, max_l0, max_l1)


def _local_mem_budget_bytes(
    cl_device: Any,
    explicit_budget: int | None,
) -> int:
    if explicit_budget is not None:
        return max(0, int(explicit_budget))
    if cl_device is not None:
        raw = getattr(cl_device, "local_mem_size", None)
        if isinstance(raw, int) and not isinstance(raw, bool) and raw > 0:
            return min(_DEFAULT_LOCAL_MEM_CAP, raw // 2)
    return _DEFAULT_LOCAL_MEM_CAP


def _scratchpad_bytes(
    ndim: int,
    shape_in: tuple[int, ...],
    shape_out: tuple[int, ...],
    dtype_work: Any,
) -> int:
    elem_bytes = np.dtype(dtype_work).itemsize
    if ndim == 1:
        return 0
    if ndim == 2:
        _n0, n1 = shape_in
        m0, _m1 = shape_out
        return m0 * n1 * elem_bytes
    _n0, n1, n2 = shape_in
    m0, m1, _m2 = shape_out
    return (m0 * n1 * n2 + m0 * m1 * n2) * elem_bytes


def _specialize_if_needed(
    prog: Any,
    ndim: int,
    shape_in: tuple[int, ...],
    shape_out: tuple[int, ...],
    dtype_work: Any,
) -> Any:
    """Bind any remaining unbound mode Consts or DTypes on ``prog``."""
    if not getattr(prog, "is_generic", False):
        return prog
    unbound_consts = getattr(prog, "unbound_const_params", {})
    unbound_types = getattr(prog, "unbound_type_params", ())
    const_bindings: dict[str, Any] = {}
    for k in range(ndim):
        nk = f"n{k}"
        mk = f"m{k}"
        if nk in unbound_consts:
            const_bindings[nk] = int(shape_in[k])
        if mk in unbound_consts:
            const_bindings[mk] = int(shape_out[k])
    type_bindings: dict[Any, Any] = {}
    work_dt = np.dtype(dtype_work).type
    for dt in unbound_types:
        type_bindings[dt] = work_dt
    if not const_bindings and not type_bindings:
        return prog
    return prog.specialize(type_bindings or None, **const_bindings)


def schedule_separable_contract(
    prog: Any,
    *,
    ndim: int,
    shape_in: Sequence[int],
    shape_out: Sequence[int],
    dtype_work: Any,
    device: Any = "auto",
    cl_device: Any = None,
    local_mem_budget: int | None = None,
    fused: str | bool = "auto",
) -> Any:
    """Build a portable, verified :class:`Schedule` or :class:`LaunchPlan` for ``prog``.

    * **Portable Fused ``__local`` GPU Schedule**: On GPU (``device="gpu"``,
      ``device="opencl"``, ``fused=True`` on OpenCL, or ``device="auto"`` with
      a GPU ``cl_device``), when intermediate scratchpads fit within the device's
      local-memory budget (``<= min(32 KiB, local_mem_size // 2)`` by default),
      uses :meth:`Schedule.fuse_stages` + :meth:`Schedule.alias_scratchpads` to
      fuse all stages into a single verified OpenCL kernel with ``__local``
      intermediates and automatic ``max_work_group_size`` clamping.
    * **Automatic Large-Mode Fallback**: When intermediate scratchpads exceed
      the local-memory budget (or ``fused=False``), falls back cleanly to a
      verified multi-phase :class:`~loopty.launches.LaunchPlan` using
      :meth:`Schedule.parallel_for` per stage so ``CL_OUT_OF_RESOURCES`` never
      occurs.
    * **Portable CPU Schedule**: On host C (or OpenCL CPU with ``fused="auto"``),
      fuses into thread-private / OpenMP-parallel loops without unnecessary
      ``__local`` barriers when L1-sized, falling back to per-stage parallel
      loops for huge modes.
    """
    from loopty.launches import launch_plan
    from loopty.schedule import Schedule

    if isinstance(ndim, bool) or not isinstance(ndim, int) or ndim not in (1, 2, 3):
        raise ValueError(f"ndim must be 1, 2, or 3, got {ndim!r}")
    s_in = tuple(int(v) for v in shape_in)
    s_out = tuple(int(v) for v in shape_out)
    if len(s_in) != ndim or len(s_out) != ndim:
        raise ValueError(
            f"shape_in ({s_in}) and shape_out ({s_out}) must both have length {ndim}"
        )
    if any(v < 1 for v in (*s_in, *s_out)):
        raise ValueError(
            f"shape_in ({s_in}) and shape_out ({s_out}) must be positive"
        )
    if fused not in ("auto", True, False):
        raise ValueError(f"fused must be 'auto', True, or False, got {fused!r}")

    resolved_cl_dev = cl_device if cl_device is not None else _extract_device(device)
    if isinstance(device, str):
        dev_str = device.lower()
        if dev_str not in ("auto", "c", "host", "cpu", "gpu", "opencl"):
            raise ValueError(
                "device must be 'auto', 'c', 'cpu', 'gpu', 'opencl', or an "
                f"OpenCL device/queue/context; got {device!r}"
            )
    else:
        dev_str = "auto"

    # Determine target ("c" vs "opencl") and profile ("c", "ocl_gpu", "ocl_cpu").
    if dev_str in ("c", "host") or (
        dev_str in ("auto", "cpu") and resolved_cl_dev is None
    ):
        mode = "c"
    elif dev_str in ("gpu", "opencl"):
        mode = "ocl_gpu"
    elif dev_str == "cpu":
        mode = "ocl_gpu" if fused is True else "ocl_cpu"
    else:  # auto with resolved_cl_dev
        if _is_cl_cpu(resolved_cl_dev):
            mode = "ocl_gpu" if fused is True else "ocl_cpu"
        else:
            mode = "ocl_gpu"

    spec_prog = _specialize_if_needed(prog, ndim, s_in, s_out, dtype_work)
    local_bytes = _scratchpad_bytes(ndim, s_in, s_out, dtype_work)
    budget = _local_mem_budget_bytes(resolved_cl_dev, local_mem_budget)

    # 1D contraction: single kernel, no intermediate scratchpad.
    if ndim == 1:
        if mode == "c":
            return Schedule(spec_prog, target="c").parallel(spec_prog.b)
        if mode == "ocl_cpu":
            return Schedule(spec_prog, target="opencl").on_groups(spec_prog.b)
        dev_arg = resolved_cl_dev if resolved_cl_dev is not None else "auto"
        return Schedule(spec_prog, target="opencl").parallel_for(
            (spec_prog.b, spec_prog.i0), device=dev_arg
        )

    # Host C (2D / 3D)
    if mode == "c":
        if ndim == 2:
            if fused is not False and local_bytes <= budget:
                return Schedule(spec_prog, target="c").fuse_stages(
                    (spec_prog.s0_2d.b, spec_prog.s1_2d.b),
                    shared=(spec_prog.t0,),
                    memory="private",
                    group_axis=0,
                )
            return (
                Schedule(spec_prog, target="c")
                .parallel(spec_prog.s0_2d.b)
                .parallel(spec_prog.s1_2d.b)
            )
        if fused is not False and local_bytes <= budget:
            return Schedule(spec_prog, target="c").fuse_stages(
                (spec_prog.s0_3d.b, spec_prog.s1_3d.b, spec_prog.s2_3d.b),
                shared=(spec_prog.t0, spec_prog.t1),
                memory="private",
                group_axis=0,
            )
        return (
            Schedule(spec_prog, target="c")
            .parallel(spec_prog.s0_3d.b)
            .parallel(spec_prog.s1_3d.b)
            .parallel(spec_prog.s2_3d.b)
        )

    # OpenCL CPU (2D / 3D): fused private scratchpads (no barriers) when L1-sized.
    if mode == "ocl_cpu":
        if fused is not False and local_bytes <= budget:
            if ndim == 2:
                return Schedule(spec_prog, target="opencl").fuse_stages(
                    (spec_prog.s0_2d.b, spec_prog.s1_2d.b),
                    shared=(spec_prog.t0,),
                    memory="private",
                    group_axis=0,
                )
            return Schedule(spec_prog, target="opencl").fuse_stages(
                (spec_prog.s0_3d.b, spec_prog.s1_3d.b, spec_prog.s2_3d.b),
                shared=(spec_prog.t0, spec_prog.t1),
                memory="private",
                group_axis=0,
            )
        base = Schedule(spec_prog, target="opencl")
        if ndim == 2:
            return launch_plan(
                base,
                after=(spec_prog.s0_2d,),
                schedules=[
                    lambda s: s.on_groups(spec_prog.s0_2d.b),
                    lambda s: s.on_groups(spec_prog.s1_2d.b),
                ],
            )
        return launch_plan(
            base,
            after=(spec_prog.s0_3d, spec_prog.s1_3d),
            schedules=[
                lambda s: s.on_groups(spec_prog.s0_3d.b),
                lambda s: s.on_groups(spec_prog.s1_3d.b),
                lambda s: s.on_groups(spec_prog.s2_3d.b),
            ],
        )

    # OpenCL GPU (2D / 3D): fused __local when within budget, else LaunchPlan.
    # For explicit fused=True with no custom budget, allow up to half local_mem_size
    # (or 32 KiB cap) so we never trigger CL_OUT_OF_RESOURCES.
    if fused is not False and local_bytes <= budget:
        max_wg, max_l0, max_l1 = _device_wg_limits(resolved_cl_dev)
        if ndim == 2:
            _n0, n1 = s_in
            m0, m1 = s_out
            wg0 = max(n1, m1)
            wg1 = m0
            if wg0 <= min(max_wg, max_l0):
                sched = Schedule(spec_prog, target="opencl").fuse_stages(
                    (spec_prog.s0_2d.b, spec_prog.s1_2d.b),
                    shared=(spec_prog.t0,),
                    memory="local",
                    group_axis=0,
                    alias_shared=True,
                )
                if wg1 > 1 and wg0 * wg1 <= max_wg and wg1 <= max_l1:
                    sched = sched.on_items(
                        spec_prog.s0_2d.i0, spec_prog.s1_2d.i0, axis=1
                    )
                return sched
            ls = _prev_pow2(min(max_wg, max_l0, 64))
            return Schedule(spec_prog, target="opencl").fuse_stages(
                (spec_prog.s0_2d.b, spec_prog.s1_2d.b),
                shared=(spec_prog.t0,),
                memory="local",
                group_axis=0,
                local_size=ls,
                alias_shared=True,
            )

        _n0, n1, n2 = s_in
        _m0, m1, m2 = s_out
        wg0 = max(n2, m2)
        wg1 = max(n1, m1)
        if wg0 <= min(max_wg, max_l0):
            sched = Schedule(spec_prog, target="opencl").fuse_stages(
                (spec_prog.s0_3d.b, spec_prog.s1_3d.b, spec_prog.s2_3d.b),
                shared=(spec_prog.t0, spec_prog.t1),
                memory="local",
                group_axis=0,
                alias_shared=True,
            )
            if wg1 > 1 and wg0 * wg1 <= max_wg and wg1 <= max_l1:
                sched = sched.on_items(
                    spec_prog.s0_3d.j1,
                    spec_prog.s1_3d.i1,
                    spec_prog.s2_3d.i1,
                    axis=1,
                )
            return sched
        ls = _prev_pow2(min(max_wg, max_l0, 64))
        return Schedule(spec_prog, target="opencl").fuse_stages(
            (spec_prog.s0_3d.b, spec_prog.s1_3d.b, spec_prog.s2_3d.b),
            shared=(spec_prog.t0, spec_prog.t1),
            memory="local",
            group_axis=0,
            local_size=ls,
            alias_shared=True,
        )

    # Large-mode OpenCL fallback: multi-phase LaunchPlan with adaptive parallel_for.
    dev_arg = resolved_cl_dev if resolved_cl_dev is not None else "auto"
    base = Schedule(spec_prog, target="opencl")
    if ndim == 2:
        return launch_plan(
            base,
            after=(spec_prog.s0_2d,),
            schedules=[
                lambda s: s.parallel_for(
                    (spec_prog.s0_2d.b, spec_prog.s0_2d.j1), device=dev_arg
                ),
                lambda s: s.parallel_for(
                    (spec_prog.s1_2d.b, spec_prog.s1_2d.i1), device=dev_arg
                ),
            ],
        )
    return launch_plan(
        base,
        after=(spec_prog.s0_3d, spec_prog.s1_3d),
        schedules=[
            lambda s: s.parallel_for(
                (spec_prog.s0_3d.b, spec_prog.s0_3d.j2), device=dev_arg
            ),
            lambda s: s.parallel_for(
                (spec_prog.s1_3d.b, spec_prog.s1_3d.j2), device=dev_arg
            ),
            lambda s: s.parallel_for(
                (spec_prog.s2_3d.b, spec_prog.s2_3d.i2), device=dev_arg
            ),
        ],
    )


def _get_compiled_contract(
    *,
    ndim: int,
    shape_in: tuple[int, ...],
    shape_out: tuple[int, ...],
    tx: np.dtype,
    tf: np.dtype,
    tout: np.dtype,
    accumulate: bool,
    queue: Any,
    fused: str | bool,
    local_mem_budget: int | None,
) -> Any:
    """Return a weakly context-cached compiled runner for ``contract_nd``."""
    from loopty.compiled import _inner_context

    templates = _ensure_templates()
    tx_t = np.dtype(tx).type
    tf_t = np.dtype(tf).type
    tout_t = np.dtype(tout).type

    def _build_specialized() -> Any:
        prog = make_separable_contract_kernel(ndim, accumulate=accumulate)
        const_kw: dict[str, int] = {}
        for k in range(ndim):
            const_kw[f"n{k}"] = shape_in[k]
            const_kw[f"m{k}"] = shape_out[k]
        return prog.specialize(
            {
                templates["TX"]: tx_t,
                templates["TF"]: tf_t,
                templates["TOUT"]: tout_t,
            },
            **const_kw,
        )

    if queue is None:
        key = (
            "nd",
            ndim,
            shape_in,
            shape_out,
            str(np.dtype(tx)),
            str(np.dtype(tf)),
            str(np.dtype(tout)),
            bool(accumulate),
            fused,
            local_mem_budget,
        )
        with _COMPILED_LOCK:
            runner = _HOST_COMPILED_CACHE.get(key)
            if runner is not None:
                return runner
            spec_prog = _build_specialized()
            sched = schedule_separable_contract(
                spec_prog,
                ndim=ndim,
                shape_in=shape_in,
                shape_out=shape_out,
                dtype_work=tout_t,
                device="c",
                fused=fused,
                local_mem_budget=local_mem_budget,
            )
            runner = sched.compiled()
            _HOST_COMPILED_CACHE[key] = runner
            return runner

    ctx = queue.context
    dev = queue.device
    dev_id = getattr(dev, "int_ptr", id(dev))
    key = (
        "nd",
        dev_id,
        ndim,
        shape_in,
        shape_out,
        str(np.dtype(tx)),
        str(np.dtype(tf)),
        str(np.dtype(tout)),
        bool(accumulate),
        fused,
        local_mem_budget,
    )
    with _COMPILED_LOCK:
        by_ctx = _OCL_COMPILED_CACHE.get(ctx)
        if by_ctx is None:
            by_ctx = {}
            _OCL_COMPILED_CACHE[ctx] = by_ctx
        runner = by_ctx.get(key)
        if runner is not None:
            return runner
        spec_prog = _build_specialized()
        sched = schedule_separable_contract(
            spec_prog,
            ndim=ndim,
            shape_in=shape_in,
            shape_out=shape_out,
            dtype_work=tout_t,
            device="auto",
            cl_device=dev,
            fused=fused,
            local_mem_budget=local_mem_budget,
        )
        runner = sched.compiled(_inner_context(ctx))
        by_ctx[key] = runner
        return runner


def _get_compiled_axis(
    *,
    n_in: int,
    n_out: int,
    tx: np.dtype,
    tf: np.dtype,
    tout: np.dtype,
    accumulate: bool,
    queue: Any,
) -> Any:
    """Return a weakly context-cached compiled runner for single-axis contraction."""
    from loopty.compiled import _inner_context
    from loopty.schedule import Schedule

    templates = _ensure_templates()
    tx_t = np.dtype(tx).type
    tf_t = np.dtype(tf).type
    tout_t = np.dtype(tout).type

    def _build_specialized() -> Any:
        knl = _get_axis_kernel(accumulate)
        return knl.specialize(
            {
                templates["TX"]: tx_t,
                templates["TF"]: tf_t,
                templates["TOUT"]: tout_t,
            },
            n_in=int(n_in),
            n_out=int(n_out),
        )

    if queue is None:
        key = (
            "axis",
            n_in,
            n_out,
            str(np.dtype(tx)),
            str(np.dtype(tf)),
            str(np.dtype(tout)),
            bool(accumulate),
        )
        with _COMPILED_LOCK:
            runner = _HOST_COMPILED_CACHE.get(key)
            if runner is not None:
                return runner
            spec = _build_specialized()
            sched = Schedule(spec, target="c").parallel(spec.o)
            runner = sched.compiled()
            _HOST_COMPILED_CACHE[key] = runner
            return runner

    ctx = queue.context
    dev = queue.device
    dev_id = getattr(dev, "int_ptr", id(dev))
    key = (
        "axis",
        dev_id,
        n_in,
        n_out,
        str(np.dtype(tx)),
        str(np.dtype(tf)),
        str(np.dtype(tout)),
        bool(accumulate),
    )
    with _COMPILED_LOCK:
        by_ctx = _OCL_COMPILED_CACHE.get(ctx)
        if by_ctx is None:
            by_ctx = {}
            _OCL_COMPILED_CACHE[ctx] = by_ctx
        runner = by_ctx.get(key)
        if runner is not None:
            return runner
        spec = _build_specialized()
        if _is_cl_cpu(dev):
            sched = Schedule(spec, target="opencl").on_groups(spec.o)
        else:
            sched = Schedule(spec, target="opencl").parallel_for(
                (spec.o, spec.k), device=dev
            )
        runner = sched.compiled(_inner_context(ctx))
        by_ctx[key] = runner
        return runner


def _ensure_contiguous_device(arr: Any, dtype: np.dtype, queue: Any) -> Any:
    """Ensure ``arr`` is a contiguous ``cla.Array`` with ``dtype`` on ``queue``."""
    import pyopencl.array as ca

    from loopty.compiled import on_a_device

    if on_a_device(arr):
        cur = arr
        if np.dtype(cur.dtype) != np.dtype(dtype):
            cur = cur.astype(dtype, queue=queue)
        if not cur.flags.c_contiguous:
            cur = cur.copy(queue=queue)
        return cur
    host = np.ascontiguousarray(np.asarray(arr, dtype=dtype))
    return ca.to_device(queue, host)


def _ensure_contiguous_host(arr: Any, dtype: np.dtype) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(arr, dtype=dtype))


def _alloc_array(
    shape: tuple[int, ...], dtype: np.dtype, queue: Any, *, zero: bool
) -> Any:
    if queue is None:
        return np.zeros(shape, dtype=dtype) if zero else np.empty(shape, dtype=dtype)
    import pyopencl.array as ca

    return (
        ca.zeros(queue, shape, dtype=dtype)
        if zero
        else ca.empty(queue, shape, dtype=dtype)
    )


def _run_identity_copy(
    x_arr: Any,
    out_arr: Any,
    *,
    accumulate: bool,
    queue: Any,
) -> Any:
    if queue is None:
        if accumulate:
            out_arr += x_arr
        else:
            np.copyto(out_arr, x_arr)
        return out_arr
    # OpenCL device array
    x_cast = (
        x_arr.astype(out_arr.dtype, queue=queue)
        if np.dtype(x_arr.dtype) != np.dtype(out_arr.dtype)
        else x_arr
    )
    if accumulate:
        out_arr += x_cast
    else:
        out_arr[:] = x_cast
    return out_arr


def _run_axis_sequence(
    x_arr: Any,
    full_factors: list[Any | None],
    out_arr: Any,
    *,
    tf_dtype: np.dtype,
    tout_dtype: np.dtype,
    accumulate: bool,
    queue: Any,
) -> Any:
    """Contract ``x_arr`` sequentially over all non-None entries of ``full_factors``."""
    active = [(ax, f) for ax, f in enumerate(full_factors) if f is not None]
    if not active:
        return _run_identity_copy(x_arr, out_arr, accumulate=accumulate, queue=queue)

    cur = x_arr
    cur_shape = list(cur.shape)
    for step_idx, (ax, factor) in enumerate(active):
        is_last = step_idx == len(active) - 1
        n_in = cur_shape[ax]
        n_out = int(factor.shape[0])
        bo = math.prod(cur_shape[:ax]) if ax > 0 else 1
        bi = math.prod(cur_shape[ax + 1 :]) if ax + 1 < len(cur_shape) else 1

        next_shape = list(cur_shape)
        next_shape[ax] = n_out
        if is_last:
            dst = out_arr
            step_acc = accumulate
        else:
            dst = _alloc_array(tuple(next_shape), tout_dtype, queue, zero=False)
            step_acc = False

        runner = _get_compiled_axis(
            n_in=n_in,
            n_out=n_out,
            tx=np.dtype(cur.dtype),
            tf=tf_dtype,
            tout=np.dtype(dst.dtype),
            accumulate=step_acc,
            queue=queue,
        )
        x_view = cur.reshape((bo, n_in, bi))
        out_view = dst.reshape((bo, n_out, bi))
        if queue is None:
            runner(x=x_view, a=factor, out=out_view)
        else:
            runner(queue=queue, x=x_view, a=factor, out=out_view)

        cur = dst
        cur_shape = next_shape
    return out_arr


def contract_nd(
    x: Any,
    factors: Sequence[Any | None],
    *,
    out: Any = None,
    accumulate: bool = False,
    queue: Any = None,
    axes: Sequence[int] | None = None,
    fused: str | bool = "auto",
    local_mem_budget: int | None = None,
) -> Any:
    """Apply a batched or unbatched separable N-D tensor contraction.

    Parameters
    ----------
    x:
        Input NumPy array or PyOpenCL ``cla.Array`` of shape ``(B, n0, ...)``
        (batched) or ``(n0, ...)`` (unbatched).
    factors:
        Sequence of 2D factor matrices ``(a0, ...)``, each of shape
        ``(mk, nk)`` (or ``None`` to skip an identity axis).
    out:
        Optional pre-allocated output array of matching shape. Written in
        place when provided.
    accumulate:
        When ``True``, adds the contraction result into ``out`` (``+=``).
    queue:
        Optional ``pyopencl.CommandQueue``. Inferred automatically from
        ``x`` / ``out`` / ``factors`` when any operand is a PyOpenCL array.
    axes:
        Optional explicit axes of ``x`` corresponding to ``factors``. When
        ``None``, ``factors`` corresponds to the spatial axes of ``x``
        (trailing ``len(factors)`` axes when ``x.ndim == len(factors) + 1``,
        or all axes when ``x.ndim == len(factors)``).
    fused:
        ``"auto"`` (default), ``True``, or ``False``; passed through to
        :func:`schedule_separable_contract`.
    local_mem_budget:
        Optional override (bytes) for the fused ``__local`` scratchpad cap.
    """
    from loopty.compiled import on_a_device

    factors_list = list(factors)
    if not factors_list:
        raise ValueError("factors must be a non-empty sequence")

    # Detect OpenCL mode and resolve queue.
    any_device = (
        on_a_device(x)
        or (out is not None and on_a_device(out))
        or any(f is not None and on_a_device(f) for f in factors_list)
    )
    resolved_queue = queue
    if resolved_queue is None and any_device:
        for obj in (x, out, *factors_list):
            if obj is not None and on_a_device(obj):
                q = getattr(obj, "queue", None)
                if q is not None:
                    resolved_queue = q
                    break
        if resolved_queue is None:
            raise TypeError(
                "contract_nd() with PyOpenCL arrays requires a CommandQueue"
            )
    use_opencl = resolved_queue is not None
    return_device = any_device or (out is not None and on_a_device(out))

    # Resolve full per-axis factor mapping across x.ndim.
    x_ndim = len(x.shape)
    if axes is None:
        if x_ndim == len(factors_list) + 1:
            full_factors: list[Any | None] = [None, *factors_list]
        elif x_ndim == len(factors_list):
            full_factors = list(factors_list)
        else:
            raise ValueError(
                f"x with shape {tuple(x.shape)} is incompatible with "
                f"{len(factors_list)} factor(s); expected ndim "
                f"{len(factors_list)} (unbatched) or {len(factors_list) + 1} (batched)"
            )
    else:
        axes_list = list(axes)
        if len(axes_list) != len(factors_list):
            raise ValueError(
                f"axes length ({len(axes_list)}) must match factors length "
                f"({len(factors_list)})"
            )
        norm_axes: list[int] = []
        seen_axes: set[int] = set()
        for raw_ax in axes_list:
            if isinstance(raw_ax, bool) or not isinstance(raw_ax, int):
                raise TypeError(f"axis must be an int, got {raw_ax!r}")
            ax = raw_ax + x_ndim if raw_ax < 0 else raw_ax
            if not 0 <= ax < x_ndim:
                raise ValueError(
                    f"axis {raw_ax} out of bounds for array of ndim {x_ndim}"
                )
            if ax in seen_axes:
                raise ValueError(f"duplicate axis {raw_ax} in axes")
            seen_axes.add(ax)
            norm_axes.append(ax)
        full_factors = [None] * x_ndim
        for ax, f in zip(norm_axes, factors_list, strict=True):
            full_factors[ax] = f

    # Validate factor shapes and compute output shape.
    out_shape_list = list(int(s) for s in x.shape)
    active_factors: list[Any] = []
    for ax, f in enumerate(full_factors):
        if f is None:
            continue
        if len(f.shape) != 2:
            raise ValueError(
                f"factor for axis {ax} must be 2D (m_k, n_k), "
                f"got shape {tuple(f.shape)}"
            )
        m_k, n_k = int(f.shape[0]), int(f.shape[1])
        if n_k != int(x.shape[ax]):
            raise ValueError(
                f"factor for axis {ax} has input extent {n_k}, "
                f"expected {int(x.shape[ax])}"
            )
        out_shape_list[ax] = m_k
        active_factors.append(f)
    out_shape = tuple(out_shape_list)

    # Resolve dtypes cleanly (preserving mixed real/complex without widening x).
    dx = np.dtype(x.dtype)
    if dx.kind not in ("f", "c"):
        dx = np.dtype(np.float64)
    if active_factors:
        factor_dtypes = []
        for f in active_factors:
            df = np.dtype(f.dtype)
            if df.kind not in ("f", "c"):
                df = np.dtype(np.float64)
            factor_dtypes.append(df)
        tf_dtype = np.result_type(*factor_dtypes)
    else:
        tf_dtype = dx

    if out is not None:
        if tuple(int(s) for s in out.shape) != out_shape:
            raise ValueError(
                f"out has shape {tuple(out.shape)}, expected {out_shape}"
            )
        tout_dtype = np.dtype(out.dtype)
        if tout_dtype.kind not in ("f", "c"):
            raise TypeError(
                f"out must have floating or complex dtype, got {tout_dtype}"
            )
    else:
        tout_dtype = np.result_type(dx, tf_dtype)

    # Handle empty tensor / empty batch cleanly without launching kernels.
    if 0 in x.shape or 0 in out_shape:
        if out is not None:
            if not accumulate:
                if on_a_device(out):
                    out.fill(0)
                else:
                    out.fill(0)
            return out
        if return_device:
            return _alloc_array(out_shape, tout_dtype, resolved_queue, zero=True)
        return np.zeros(out_shape, dtype=tout_dtype)

    # Prepare contiguous arrays in target address space.
    if use_opencl:
        x_work = _ensure_contiguous_device(x, dx, resolved_queue)
        factors_work = [
            None
            if f is None
            else _ensure_contiguous_device(f, tf_dtype, resolved_queue)
            for f in full_factors
        ]
        if out is not None and on_a_device(out) and out.flags.c_contiguous:
            out_work = out
            copy_back_host = False
            copy_back_device = False
        elif out is not None and on_a_device(out):
            out_work = (
                out.copy(queue=resolved_queue)
                if accumulate
                else _alloc_array(out_shape, tout_dtype, resolved_queue, zero=False)
            )
            copy_back_host = False
            copy_back_device = True
        elif out is not None:
            # Host out with OpenCL queue
            out_work = (
                _ensure_contiguous_device(out, tout_dtype, resolved_queue)
                if accumulate
                else _alloc_array(out_shape, tout_dtype, resolved_queue, zero=False)
            )
            copy_back_host = True
            copy_back_device = False
        else:
            out_work = _alloc_array(
                out_shape, tout_dtype, resolved_queue, zero=bool(accumulate)
            )
            copy_back_host = not return_device
            copy_back_device = False
    else:
        x_work = _ensure_contiguous_host(x, dx)
        factors_work = [
            None if f is None else _ensure_contiguous_host(f, tf_dtype)
            for f in full_factors
        ]
        if out is not None and out.flags.c_contiguous:
            out_work = out
            copy_back_host = False
        elif out is not None:
            out_work = (
                np.ascontiguousarray(out, dtype=tout_dtype)
                if accumulate
                else np.empty(out_shape, dtype=tout_dtype)
            )
            copy_back_host = True
        else:
            out_work = (
                np.zeros(out_shape, dtype=tout_dtype)
                if accumulate
                else np.empty(out_shape, dtype=tout_dtype)
            )
            copy_back_host = False
        copy_back_device = False

    # Check whether active factors form a contiguous trailing block of length 1, 2, or 3
    # (the primary hot path hitting our verified fused 1D/2D/3D schedules!).
    active_indices = [i for i, f in enumerate(factors_work) if f is not None]
    if not active_indices:
        _run_identity_copy(
            x_work, out_work, accumulate=bool(accumulate), queue=resolved_queue
        )
    else:
        k = len(active_indices)
        trailing_block = (
            k in (1, 2, 3) and active_indices == list(range(x_ndim - k, x_ndim))
        )
        if trailing_block:
            lead_dims = x_work.shape[: x_ndim - k]
            batch_size = math.prod(lead_dims) if lead_dims else 1
            shape_in = tuple(int(s) for s in x_work.shape[x_ndim - k :])
            shape_out = tuple(int(s) for s in out_shape[x_ndim - k :])
            x_b = x_work.reshape((batch_size, *shape_in))
            out_b = out_work.reshape((batch_size, *shape_out))
            runner = _get_compiled_contract(
                ndim=k,
                shape_in=shape_in,
                shape_out=shape_out,
                tx=dx,
                tf=tf_dtype,
                tout=tout_dtype,
                accumulate=bool(accumulate),
                queue=resolved_queue,
                fused=fused,
                local_mem_budget=local_mem_budget,
            )
            call_kw: dict[str, Any] = {"x": x_b, "out": out_b}
            for idx_f, ax in enumerate(active_indices):
                call_kw[f"a{idx_f}"] = factors_work[ax]
            if resolved_queue is None:
                runner(**call_kw)
            else:
                runner(queue=resolved_queue, **call_kw)
        else:
            # Non-trailing or >3D active axes (e.g. (a0, None, a2) or (a0, a1, None)):
            # execute zero-transpose contiguous single-axis passes.
            _run_axis_sequence(
                x_work,
                factors_work,
                out_work,
                tf_dtype=tf_dtype,
                tout_dtype=tout_dtype,
                accumulate=bool(accumulate),
                queue=resolved_queue,
            )

    if use_opencl:
        if copy_back_device and out is not None:
            out[:] = out_work
            return out
        if copy_back_host:
            host_res = out_work.get()
            if out is not None:
                np.copyto(out, host_res)
                return out
            return host_res
        return out_work

    if copy_back_host and out is not None:
        np.copyto(out, out_work)
        return out
    return out_work


def _parse_separable_einsum(
    spec: str,
    n_operands: int,
) -> tuple[int, list[tuple[int, bool] | None]]:
    """Parse a separable einsum spec into ``(x_operand_idx, per_axis_factors)``.

    Each element of ``per_axis_factors`` is either ``None`` (uncontracted axis)
    or ``(operand_idx, transpose_factor)`` where ``transpose_factor=True`` when
    the factor's subscripts are ``(in_idx, out_idx)`` instead of
    ``(out_idx, in_idx)``.
    """
    cleaned = "".join(spec.split())
    if "->" not in cleaned:
        raise ValueError(
            f"einsum_contract requires explicit output subscripts ('->'), got {spec!r}"
        )
    lhs, out_subs = cleaned.split("->", 1)
    if "->" in out_subs:
        raise ValueError(f"malformed einsum spec {spec!r}")
    in_subs = lhs.split(",")
    if len(in_subs) != n_operands:
        raise ValueError(
            f"einsum spec {spec!r} specifies {len(in_subs)} operand(s), "
            f"got {n_operands}"
        )
    if n_operands < 2:
        raise ValueError(
            f"einsum_contract expects a tensor and at least one factor matrix, "
            f"got {spec!r}"
        )

    for s in (*in_subs, out_subs):
        if not s or not all(ch.isalpha() for ch in s):
            raise ValueError(
                f"einsum_contract supports simple alphabetic subscripts only, "
                f"got {spec!r}"
            )
        if len(set(s)) != len(s):
            raise ValueError(
                f"repeated index in operand or output is not supported in "
                f"separable einsum spec {spec!r}"
            )

    out_set = set(out_subs)

    def _try_candidate(x_idx: int) -> list[tuple[int, bool] | None] | None:
        s_x = in_subs[x_idx]
        x_set = set(s_x)
        # Map contracted input letter -> (operand_idx, out_letter, transpose)
        contract_map: dict[str, tuple[int, str, bool]] = {}
        produced_out: set[str] = set()

        for f_idx, s_f in enumerate(in_subs):
            if f_idx == x_idx:
                continue
            if len(s_f) != 2:
                return None
            c0, c1 = s_f[0], s_f[1]
            c0_in_x = c0 in x_set
            c1_in_x = c1 in x_set
            if c0_in_x == c1_in_x:
                # Either both in X or neither in X -> non-separable.
                return None
            if c0_in_x:
                in_ch, out_ch, needs_t = c0, c1, True
            else:
                in_ch, out_ch, needs_t = c1, c0, False
            if in_ch in out_set:
                # Contracted index cannot remain in output (would be Hadamard/batch).
                return None
            if out_ch not in out_set:
                # Chained contraction between factors (non-separable).
                return None
            if in_ch in contract_map or out_ch in produced_out:
                return None
            contract_map[in_ch] = (f_idx, out_ch, needs_t)
            produced_out.add(out_ch)

        per_axis: list[tuple[int, bool] | None] = []
        natural_out_chars: list[str] = []
        for ch in s_x:
            if ch in contract_map:
                f_idx, out_ch, needs_t = contract_map[ch]
                per_axis.append((f_idx, needs_t))
                natural_out_chars.append(out_ch)
            elif ch in out_set:
                per_axis.append(None)
                natural_out_chars.append(ch)
            else:
                # Summed-over axis of X without a factor matrix.
                return None

        if "".join(natural_out_chars) != out_subs:
            return None
        return per_axis

    # Prefer the unique operand with ndim > 2; otherwise try 0, last, then rest.
    high_rank = [i for i, s in enumerate(in_subs) if len(s) > 2]
    if len(high_rank) > 1:
        raise ValueError(
            f"unsupported non-separable einsum spec {spec!r}: "
            "more than one operand has rank > 2"
        )
    if len(high_rank) == 1:
        order = high_rank
    else:
        order = list(dict.fromkeys([0, n_operands - 1, *range(n_operands)]))

    for x_idx in order:
        parsed = _try_candidate(x_idx)
        if parsed is not None:
            return x_idx, parsed

    raise ValueError(
        f"unsupported non-separable einsum spec {spec!r}: expected a tensor "
        "contracted along distinct axes by 2D factor matrices preserving axis order"
    )


def _transpose_2d(mat: Any, queue: Any) -> Any:
    from loopty.compiled import on_a_device

    if on_a_device(mat):
        import pyopencl.array as ca

        q = queue if queue is not None else getattr(mat, "queue", None)
        # Factor matrices are tiny (mk x nk); transpose cleanly.
        return ca.to_device(q, np.ascontiguousarray(mat.get().T))
    return np.ascontiguousarray(np.asarray(mat).T)


def einsum_contract(
    spec: str,
    *operands: Any,
    out: Any = None,
    accumulate: bool = False,
    queue: Any = None,
    fused: str | bool = "auto",
) -> Any:
    """Execute a separable tensor contraction written in Einstein notation.

    Supports batched and unbatched separable patterns such as:

    * ``"bi,pi->bp"`` (1D batched)
    * ``"bij,pi,qj->bpq"`` (2D batched)
    * ``"bijk,pi,qj,rk->bpqr"`` (3D batched)
    * ``"ijk,pi,qj,rk->pqr"`` (3D unbatched)
    * ``"bijk,pi,rk->bpjr"`` (3D with skipped middle identity axis)
    * ``"ir,js,brs->bij"`` (factors listed before tensor)
    * ``"bijk,ip,jq,kr->bpqr"`` (transposed factor subscripts)

    Raises :class:`ValueError` for unsupported or non-separable specs.
    """
    x_idx, per_axis = _parse_separable_einsum(spec, len(operands))
    x = operands[x_idx]
    if len(x.shape) != len(per_axis):
        raise ValueError(
            f"operand {x_idx} has ndim {len(x.shape)}, expected {len(per_axis)} "
            f"from spec {spec!r}"
        )

    factors_by_axis: list[Any | None] = []
    for entry in per_axis:
        if entry is None:
            factors_by_axis.append(None)
        else:
            f_idx, needs_t = entry
            mat = operands[f_idx]
            factors_by_axis.append(_transpose_2d(mat, queue) if needs_t else mat)

    # Pass explicit axes only when the leading axis is contracted (or non-standard),
    # otherwise dispatch cleanly with batched/unbatched convention.
    active_axes = [ax for ax, f in enumerate(factors_by_axis) if f is not None]
    active_factors = [factors_by_axis[ax] for ax in active_axes]
    return contract_nd(
        x,
        active_factors,
        out=out,
        accumulate=accumulate,
        queue=queue,
        axes=active_axes,
        fused=fused,
    )
