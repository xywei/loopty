"""A compiled call: a schedule built once, then called on arrays where they are."""

from __future__ import annotations

import itertools
import math
import sys
import threading
import time
import weakref
from collections import OrderedDict
from collections.abc import Iterable, Mapping, Sequence
from ctypes import addressof, c_char
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from loopty.backends.hooks import PerformanceWarning, cross_check_asked

__all__ = [
    "AdaptiveCompiled",
    "Compiled",
    "PerformanceWarning",
    "PolymorphicCompiled",
    "Prepared",
    "Rows",
    "SlowCall",
    "compiled_only",
    "on_a_device",
]


class SlowCall(UserWarning):
    """A compiled call that runs the kernel's body in Python before the kernel."""


def on_a_device(value: Any) -> bool:
    """Whether ``value`` is a pyopencl array, without importing pyopencl."""
    module = sys.modules.get("pyopencl.array")
    return module is not None and isinstance(value, module.Array)


def _where(value: Any) -> str:
    """Where an array is, in words: a refusal names it."""
    return "an array on an OpenCL device" if on_a_device(value) else "a numpy array"


class Rows:
    """A ragged argument of a compiled call: flat values and where each row starts."""

    __slots__ = ("__weakref__", "_offsets", "_values")

    def __init__(self, values: Any, *, offsets: Any) -> None:
        for what, array in (("values", values), ("offsets", offsets)):
            if not (isinstance(array, np.ndarray) or on_a_device(array)):
                raise TypeError(
                    f"the {what} of Rows are a numpy array or a pyopencl array, "
                    f"not {type(array).__name__}"
                )
            if len(array.shape) != 1:
                raise ValueError(
                    f"the {what} of Rows are one-dimensional, and these have "
                    f"shape {tuple(array.shape)}: a ragged array stores its "
                    "values flat"
                )
        if on_a_device(values) != on_a_device(offsets):
            raise TypeError(
                f"the values of Rows are {_where(values)} and its offsets "
                f"{_where(offsets)}: keep both where the call runs"
            )
        if offsets.shape[0] < 1:
            raise ValueError("offsets must be a 1-D array with at least one entry")
        if np.dtype(offsets.dtype).kind not in "iu":
            raise TypeError(
                f"the offsets of Rows are integers, and these are "
                f"{np.dtype(offsets.dtype)}"
            )
        self._values = values
        self._offsets = offsets

    @property
    def values(self) -> Any:
        """The flat values, row after row."""
        return self._values

    @property
    def offsets(self) -> Any:
        """Where each row starts in :attr:`values`, and where the last one ends."""
        return self._offsets

    @property
    def nrows(self) -> int:
        """The number of rows: one less than the number of offsets."""
        return int(self._offsets.shape[0]) - 1

    @property
    def dtype(self) -> np.dtype:
        """The dtype of the values."""
        return np.dtype(self._values.dtype)

    @property
    def on_device(self) -> bool:
        """Whether the rows are on an OpenCL device."""
        return on_a_device(self._values)

    def numpy(self) -> Any:
        """The rows on the host, as a ragged :class:`~loopty.ir.arr.Arr`; a copy."""
        from loopty.ir.arr import Arr

        if self.on_device:
            return Arr(self._values.get(), self._offsets.get())
        return Arr(self._values, self._offsets)

    def __repr__(self) -> str:
        where = "device" if self.on_device else "host"
        return (
            f"Rows({self.nrows} rows, {int(self._values.shape[0])} values of "
            f"{self.dtype}, on the {where})"
        )


def compiled_only(supplied: Mapping[str, Any]) -> None:
    """Refuse a device array or a :class:`Rows` where numpy arrays are taken."""
    for name, value in supplied.items():
        if isinstance(value, Rows):
            raise TypeError(
                f"the argument {name} is a Rows, which a compiled call takes "
                "(schedule.compiled(...)). This call takes numpy arrays and "
                f"Arr: pass {name}.numpy(), which copies the rows to the host"
            )
        if on_a_device(value):
            raise TypeError(
                f"the argument {name} is an array on an OpenCL device, which a "
                "compiled call takes: schedule.compiled(queue) builds one for "
                "the queue's device. This call takes numpy arrays and Arr"
            )


class _Missing:
    pass


#: How many sets of sizes a compiled call keeps what it made for; past them
_SIZED_KEPT = 1024


_NEEDS_VALUES = _Missing()


def _with_auto_offsets(kernel: Any, lowering: Any) -> Any:
    """Give every OpenCL ``GlobalArg`` ``offset=lp.auto`` for zero-copy views."""
    import loopy as lp

    flags = set(lowering.checks)
    updated = False
    callables = dict(kernel.callables_table)
    for name, clbl in callables.items():
        if not isinstance(clbl, lp.CallableKernel):
            continue
        sub = clbl.subkernel
        new_args = []
        changed = False
        for arg in sub.args:
            if (
                isinstance(arg, lp.ArrayArg)
                and arg.address_space == lp.AddressSpace.GLOBAL
                and arg.offset == 0
                and arg.name not in flags
            ):
                arg = arg.copy(offset=lp.auto)
                changed = True
            new_args.append(arg)
        if changed:
            updated_sub = sub.copy(args=new_args)
            if updated_sub.state >= lp.KernelState.PREPROCESSED:
                from loopy.preprocess import make_args_for_offsets_and_strides

                updated_sub = make_args_for_offsets_and_strides(updated_sub)
            callables[name] = clbl.copy(subkernel=updated_sub)
            updated = True
    if not updated:
        return kernel
    return kernel.copy(callables_table=type(kernel.callables_table)(callables))


def _resolve_opencl_binding(ctx_or_queue: Any) -> tuple[Any, Any, Any]:
    """Resolve ``ctx_or_queue`` into ``(queue_or_None, context, device_or_None)``."""
    if ctx_or_queue is None:
        return None, None, None
    if hasattr(ctx_or_queue, "context") and hasattr(ctx_or_queue, "device"):
        return ctx_or_queue, ctx_or_queue.context, ctx_or_queue.device
    if hasattr(ctx_or_queue, "devices"):
        devices = ctx_or_queue.devices
        device = devices[0] if devices else None
        return None, ctx_or_queue, device
    raise TypeError(
        "an OpenCL compiled call expects a pyopencl.Context or "
        f"pyopencl.CommandQueue, got {type(ctx_or_queue).__name__}"
    )


#: Integer widths accepted for ``Fin[...]`` / ``Distinct[Fin[...]]`` index arrays.
_FLEX_INDEX_DTYPES = (
    np.dtype(np.int32),
    np.dtype(np.int64),
    np.dtype(np.uint32),
)


def _value_deps(expr: Any, promoted: set[str]) -> set[str]:
    """Variable names in ``expr`` whose element/scalar dtype drives its value."""
    import pymbolic.primitives as prim
    from loopy.symbolic import CombineMapper

    class _Mapper(CombineMapper):
        def __init__(self) -> None:
            super().__init__()

        def combine(self, values: Any) -> set[str]:
            out: set[str] = set()
            for v in values:
                out |= v
            return out

        def map_constant(self, node: Any) -> set[str]:
            return set()

        def map_variable(self, node: Any) -> set[str]:
            return {node.name} if node.name in promoted else set()

        def map_subscript(self, node: Any) -> set[str]:
            if isinstance(node.aggregate, prim.Variable):
                return (
                    {node.aggregate.name}
                    if node.aggregate.name in promoted
                    else set()
                )
            return self.rec(node.aggregate)

        def map_comparison(self, node: Any) -> set[str]:
            return set()

        def map_logical_and(self, node: Any) -> set[str]:
            return set()

        def map_logical_or(self, node: Any) -> set[str]:
            return set()

        def map_logical_not(self, node: Any) -> set[str]:
            return set()

        def map_if(self, node: Any) -> set[str]:
            return self.rec(node.then) | self.rec(node.else_)

        def map_type_cast(self, node: Any) -> set[str]:
            dt = getattr(node.type, "numpy_dtype", None)
            if dt is None:
                try:
                    dt = np.dtype(node.type)
                except TypeError:
                    dt = None
            if dt is not None and dt.kind not in "iu":
                return set()
            return self.rec(node.child)

    return _Mapper()(expr)


def _with_variant(
    kernel: Any,
    strided_ranks: tuple[tuple[str, int], ...],
    offset_dtypes: tuple[tuple[str, np.dtype], ...] = (),
    index_dtypes: tuple[tuple[str, np.dtype], ...] = (),
) -> Any:
    """Build a loopy variant for strided arrays, int64 offsets, and/or index dtypes."""
    import loopy as lp

    strided_map = dict(strided_ranks)
    dtype_map = {**dict(offset_dtypes), **dict(index_dtypes)}
    updated = False
    callables = dict(kernel.callables_table)
    for cname, clbl in callables.items():
        if not isinstance(clbl, lp.CallableKernel):
            continue
        sub = clbl.subkernel
        new_args = []
        changed = False
        for arg in sub.args:
            if isinstance(arg, lp.ArrayArg):
                if arg.name in strided_map:
                    ndim = (
                        len(arg.shape)
                        if isinstance(arg.shape, tuple)
                        else strided_map[arg.name]
                    )
                    dim_tags = tuple("stride:auto" for _ in range(ndim))
                    arg = arg.copy(dim_tags=dim_tags, offset=lp.auto)
                    changed = True
                if (
                    arg.name in dtype_map
                    and np.dtype(arg.dtype) != dtype_map[arg.name]
                ):
                    arg = arg.copy(dtype=dtype_map[arg.name])
                    changed = True
            new_args.append(arg)
        new_temp_vars = dict(sub.temporary_variables)
        promoted = {
            name for name, dt in dtype_map.items() if dt == np.dtype(np.int64)
        }
        if promoted:
            # Promote int32 temporaries whose assigned values derive from
            while True:
                added = False
                for insn in sub.instructions:
                    if not isinstance(insn, lp.Assignment):
                        continue
                    tname = insn.assignee_name
                    tvar = new_temp_vars.get(tname)
                    if (
                        tvar is None
                        or tvar.initializer is not None
                        or tvar.dtype is None
                        or getattr(tvar.dtype, "numpy_dtype", None)
                        != np.dtype(np.int32)
                    ):
                        continue
                    if _value_deps(insn.expression, promoted) & promoted:
                        new_temp_vars[tname] = tvar.copy(dtype=np.dtype(np.int64))
                        promoted.add(tname)
                        changed = True
                        added = True
                if not added:
                    break
        if changed:
            updated_sub = sub.copy(
                args=new_args, temporary_variables=new_temp_vars
            )
            if updated_sub.state >= lp.KernelState.PREPROCESSED:
                from loopy.preprocess import make_args_for_offsets_and_strides

                updated_sub = make_args_for_offsets_and_strides(updated_sub)
            clbl_kwargs: dict[str, Any] = {"subkernel": updated_sub}
            if clbl.arg_id_to_dtype is not None:
                clbl_kwargs["arg_id_to_dtype"] = None
            callables[cname] = clbl.copy(**clbl_kwargs)
            updated = True
    if not updated:
        return kernel
    return kernel.copy(callables_table=type(kernel.callables_table)(callables))


#: Per-device (keyed by portable device identity tuple) cached preferred WG multiple.
_DEVICE_PREF_WG_LOCK = threading.RLock()
_DEVICE_PREFERRED_WG_MULTIPLE_MAX = 256
_DEVICE_PREFERRED_WG_MULTIPLE: OrderedDict[tuple[str, str, str, int], int] = (
    OrderedDict()
)


def _device_cache_key(device: Any) -> tuple[str, str, str, int] | None:
    """Return a portable cache key for an OpenCL device (never a raw C pointer)."""
    if device is None:
        return None
    vendor = str(getattr(device, "vendor", "")).strip()
    name = str(getattr(device, "name", "")).strip()
    version = str(getattr(device, "version", "")).strip()
    max_wg = getattr(device, "max_work_group_size", 0)
    if not isinstance(max_wg, int) or isinstance(max_wg, bool):
        max_wg = 0
    if not (vendor or name or version or max_wg):
        return None
    return (vendor, name, version, max_wg)


def _next_pow2(n: int) -> int:
    """Smallest power of two ``>= n`` (at least 1)."""
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def _prev_pow2(n: int) -> int:
    """Largest power of two ``<= n`` (at least 1)."""
    if n <= 1:
        return 1
    return 1 << (n.bit_length() - 1)


def _record_preferred_wg_multiple(info: Any, device: Any) -> None:
    """Cache ``CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE`` per device identity."""
    if device is None or not hasattr(info, "cl_kernels"):
        return
    key = _device_cache_key(device)
    if key is None:
        return
    with _DEVICE_PREF_WG_LOCK:
        if key in _DEVICE_PREFERRED_WG_MULTIPLE:
            _DEVICE_PREFERRED_WG_MULTIPLE.move_to_end(key)
            return
    import pyopencl as cl

    for obj in vars(info.cl_kernels).values():
        if isinstance(obj, cl.Kernel):
            try:
                pref = int(
                    obj.get_work_group_info(
                        cl.kernel_work_group_info.PREFERRED_WORK_GROUP_SIZE_MULTIPLE,
                        device,
                    )
                )
            except Exception:  # noqa: BLE001
                continue
            if pref >= 1:
                with _DEVICE_PREF_WG_LOCK:
                    _DEVICE_PREFERRED_WG_MULTIPLE.setdefault(key, pref)
                    _DEVICE_PREFERRED_WG_MULTIPLE.move_to_end(key)
                    while (
                        len(_DEVICE_PREFERRED_WG_MULTIPLE)
                        > _DEVICE_PREFERRED_WG_MULTIPLE_MAX
                    ):
                        _DEVICE_PREFERRED_WG_MULTIPLE.popitem(last=False)
                return


def _preferred_wg_multiple(device: Any) -> int | None:
    """Return cached or device-reported preferred WG multiple, if available."""
    if device is None:
        return None
    for attr in (
        "preferred_work_group_size_multiple",
        "warp_size",
        "wavefront_width",
    ):
        val = getattr(device, attr, None)
        if isinstance(val, int) and not isinstance(val, bool) and val >= 1:
            return val
    key = _device_cache_key(device)
    if key is not None:
        with _DEVICE_PREF_WG_LOCK:
            found = _DEVICE_PREFERRED_WG_MULTIPLE.get(key)
            if found is not None:
                _DEVICE_PREFERRED_WG_MULTIPLE.move_to_end(key)
            return found
    return None


def _choose_wg_tile(
    device: Any,
    outer_extent: int | None,
    inner_extent: int | None,
    *,
    prefer_inner: bool = True,
    target_wg: int | None = None,
    force_gpu: bool = False,
) -> tuple[int, int]:
    """Choose a portable ``(in_wg, out_wg)`` work-group tile for ``device``."""
    if device is None and not force_gpu:
        return (1, 1)
    dev_type = getattr(device, "type", 0) if device is not None else 0
    # OpenCL CL_DEVICE_TYPE_CPU == 2, CL_DEVICE_TYPE_GPU == 4
    if (
        not force_gpu
        and isinstance(dev_type, int)
        and bool(dev_type & 2)
        and not bool(dev_type & 4)
    ):
        return (1, 1)

    max_wg_raw = getattr(device, "max_work_group_size", None)
    max_wg = (
        int(max_wg_raw)
        if isinstance(max_wg_raw, int)
        and not isinstance(max_wg_raw, bool)
        and max_wg_raw >= 1
        else 256
    )
    if max_wg <= 1:
        return (1, 1)

    max_items = getattr(device, "max_work_item_sizes", None)
    max_l0 = max_wg
    max_l1 = max_wg
    if isinstance(max_items, Sequence) and not isinstance(max_items, str | bytes):
        if len(max_items) >= 1 and isinstance(max_items[0], int):
            max_l0 = min(max_wg, max(1, int(max_items[0])))
        if len(max_items) >= 2 and isinstance(max_items[1], int):
            max_l1 = min(max_wg, max(1, int(max_items[1])))
        elif len(max_items) == 1:
            max_l1 = 1

    if target_wg is not None:
        target = _prev_pow2(min(max_wg, max(1, int(target_wg))))
    else:
        pref = _preferred_wg_multiple(device)
        desired = min(256, max(64, pref)) if pref is not None else 64
        target = _prev_pow2(min(max_wg, desired))

    if (outer_extent is not None and outer_extent <= 0) or (
        inner_extent is not None and inner_extent <= 0
    ):
        return (1, 1)

    outer_cap = _next_pow2(int(outer_extent)) if outer_extent is not None else target
    inner_cap = _next_pow2(int(inner_extent)) if inner_extent is not None else target

    if prefer_inner:
        in_wg = _prev_pow2(min(target, max_l0, inner_cap))
        rem = max(1, target // in_wg)
        out_axis_limit = max_l0 if in_wg == 1 else max_l1
        out_wg = _prev_pow2(min(rem, out_axis_limit, outer_cap))
    else:
        out_wg = _prev_pow2(min(target, max_l0, outer_cap))
        rem = max(1, target // out_wg)
        in_axis_limit = max_l0 if out_wg == 1 else max_l1
        in_wg = _prev_pow2(min(rem, in_axis_limit, inner_cap))

    return (in_wg, out_wg)


def _shrink_tile(
    tile: tuple[int, int], *, prefer_inner: bool = True
) -> tuple[int, int] | None:
    """Return the next smaller ``(in_wg, out_wg)`` tile, or ``None`` at ``(1, 1)``."""
    in_wg, out_wg = int(tile[0]), int(tile[1])
    if in_wg <= 1 and out_wg <= 1:
        return None
    if prefer_inner:
        if out_wg > 1:
            return (in_wg, max(1, out_wg // 2))
        return (max(1, in_wg // 2), 1)
    if in_wg > 1:
        return (max(1, in_wg // 2), out_wg)
    return (1, max(1, out_wg // 2))


def _is_wg_launch_error(exc: Exception) -> bool:
    """Whether ``exc`` is an OpenCL work-group / resource launch failure."""
    cl = sys.modules.get("pyopencl")
    if cl is None:
        return False
    if not isinstance(exc, cl.Error):
        return False
    code = getattr(exc, "code", None)
    wg_codes = {
        getattr(cl.status_code, "INVALID_WORK_GROUP_SIZE", -54),
        getattr(cl.status_code, "INVALID_WORK_ITEM_SIZE", -55),
        getattr(cl.status_code, "OUT_OF_RESOURCES", -5),
    }
    if code in wg_codes:
        return True
    msg = str(exc).upper()
    return (
        "INVALID_WORK_GROUP_SIZE" in msg
        or "INVALID_WORK_ITEM_SIZE" in msg
        or "OUT_OF_RESOURCES" in msg
    )


def _query_kernel_max_wg(info: Any, device: Any) -> int | None:
    """Minimum ``CL_KERNEL_WORK_GROUP_SIZE`` across compiled OpenCL kernels."""
    if device is None or not hasattr(info, "cl_kernels"):
        return None
    import pyopencl as cl

    limits: list[int] = []
    for obj in vars(info.cl_kernels).values():
        if isinstance(obj, cl.Kernel):
            try:
                wg = int(
                    obj.get_work_group_info(
                        cl.kernel_work_group_info.WORK_GROUP_SIZE, device
                    )
                )
                if wg > 0:
                    limits.append(wg)
            except Exception:  # noqa: BLE001
                continue
    return min(limits) if limits else None


def _static_local_wg_size(kernel: Any) -> int | None:
    """Product of constant static local work-group dimensions, if concrete ints."""
    try:
        sub = kernel.default_entrypoint
        _g, local_dims = sub.get_grid_size_upper_bounds_as_exprs(
            kernel.callables_table
        )
    except Exception:  # noqa: BLE001
        return None
    if not local_dims:
        return 1
    total = 1
    for dim in local_dims:
        if isinstance(dim, int | np.integer):
            total *= int(dim)
        else:
            return None
    return total


def _resplit_schedule_for_wg(schedule: Any, max_wg: int) -> Any | None:
    """Re-replay ``schedule`` with local split product ``<= max_wg``."""
    from loopty.schedule import Schedule, _replaying

    if not isinstance(schedule, Schedule):
        return None
    steps = list(schedule._steps)
    at = list(schedule._steps_at)
    # Identify all local-axis tags (`on_items` or `tag` with `"l.<k>"`).
    local_axes: dict[Any, int] = {}
    for m, a, kw in steps:
        if m == "on_items" and a:
            axis = int(kw.get("axis", 0))
            for h in a:
                local_axes[h] = axis
        elif m == "tag" and a:
            if isinstance(a[0], Mapping):
                for h, t in a[0].items():
                    if isinstance(t, str) and t.startswith("l."):
                        try:
                            local_axes[h] = int(t[2:])
                        except ValueError:
                            continue
            elif len(a) >= 2 and isinstance(a[1], str) and a[1].startswith("l."):
                try:
                    local_axes[a[0]] = int(a[1][2:])
                except ValueError:
                    continue

    # Match splits whose `.inner` child is tagged on a local axis.
    local_splits: list[tuple[int, Any, int, int]] = []
    for idx, (m, a, _kw) in enumerate(steps):
        if (
            m == "split"
            and len(a) >= 2
            and isinstance(a[1], int)
            and not isinstance(a[1], bool)
            and a[1] > 1
        ):
            loop_handle = a[0]
            inner_h = getattr(loop_handle, "inner", None)
            if inner_h is not None and inner_h in local_axes:
                local_splits.append((idx, loop_handle, int(a[1]), local_axes[inner_h]))

    if not local_splits:
        pr_indices = [
            i for i, (m, _a, _kw) in enumerate(steps) if m == "parallel_reduce"
        ]
        if not pr_indices:
            return None
        new_wg = 1 << (max_wg.bit_length() - 1) if max_wg >= 1 else 1
        idx = pr_indices[-1]
        _method, pargs, pkwargs = steps[idx]
        old_w = pkwargs.get("width")
        if not isinstance(old_w, int) or old_w <= 1:
            return None
        new_steps = list(steps)
        new_at = list(at)
        if new_wg >= 2 and new_wg < old_w:
            new_kw = dict(pkwargs)
            new_kw["width"] = new_wg
            new_steps[idx] = ("parallel_reduce", pargs, new_kw)
        elif new_wg <= 1:
            new_steps.pop(idx)
            new_at.pop(idx)
        else:
            return None
        rebuilt = Schedule(
            schedule._first_source,
            target=schedule._target,
            sizes=dict(schedule._sizes),
            _layouts=dict(schedule._layouts) if schedule._layouts else None,
        )
        rebuilt._made_at = schedule._made_at
        try:
            return _replaying(rebuilt, new_steps, new_at)
        except Exception:  # noqa: BLE001
            return None

    # Sort descending by local_axis so l.1 (outer) shrinks before l.0 (inner).
    local_splits.sort(key=lambda item: (item[3], item[0]), reverse=True)
    current_factors = {idx: factor for idx, _h, factor, _ax in local_splits}
    if math.prod(current_factors.values()) <= max_wg:
        return None

    for idx, _h, _old_f, _ax in local_splits:
        total = math.prod(current_factors.values())
        if total <= max_wg:
            break
        cur = current_factors[idx]
        if cur <= 1:
            continue
        other = total // cur
        budget = max_wg // other if other > 0 else 0
        new_f = _prev_pow2(budget) if budget >= 2 else 1
        if new_f >= cur:
            new_f = _prev_pow2(cur - 1) if cur > 2 else 1
        current_factors[idx] = new_f

    remaining_axes = sorted({
        ax for idx, _h, _f, ax in local_splits if current_factors[idx] >= 2
    })
    axis_remap = {old_ax: new_ax for new_ax, old_ax in enumerate(remaining_axes)}

    dropped_handles = {
        h for idx, h, _f, _ax in local_splits if current_factors[idx] <= 1
    }
    dropped_inners = {h.inner for h in dropped_handles}
    dropped_outers = {h.outer: h for h in dropped_handles}
    resized_splits = {
        idx: (h, current_factors[idx])
        for idx, h, _f, _ax in local_splits
        if current_factors[idx] >= 2
    }

    def _remap_local_tag(tag_str: str) -> str:
        if tag_str.startswith("l."):
            try:
                old_ax = int(tag_str[2:])
            except ValueError:
                return tag_str
            return f"l.{axis_remap.get(old_ax, old_ax)}"
        return tag_str

    new_steps: list[tuple[str, tuple, dict]] = []
    new_at: list[str] = []
    for i, ((m, a, kw), line) in enumerate(zip(steps, at, strict=True)):
        if i in resized_splits:
            h, new_f = resized_splits[i]
            new_steps.append(("split", (h, new_f, *a[2:]), kw))
            new_at.append(line)
            continue
        if m == "split" and a and a[0] in dropped_handles:
            continue
        if m == "on_items" and a:
            kept = tuple(h for h in a if h not in dropped_inners)
            if not kept:
                continue
            old_ax = int(kw.get("axis", 0))
            new_ax = axis_remap.get(old_ax, old_ax)
            new_kw = (
                {**kw, "axis": new_ax}
                if new_ax
                else {k: v for k, v in kw.items() if k != "axis"}
            )
            new_steps.append((m, kept, new_kw))
            new_at.append(line)
            continue
        if m == "on_groups" and a:
            replaced = tuple(dropped_outers.get(h, h) for h in a)
            new_steps.append((m, replaced, kw))
            new_at.append(line)
            continue
        if m == "tag" and a:
            if isinstance(a[0], Mapping):
                cleaned = {}
                for k, v in a[0].items():
                    if k in dropped_inners:
                        continue
                    target_h = dropped_outers.get(k, k)
                    cleaned[target_h] = (
                        _remap_local_tag(v) if isinstance(v, str) else v
                    )
                if cleaned:
                    new_steps.append((m, (cleaned, *a[1:]), kw))
                    new_at.append(line)
                continue
            if len(a) >= 2:
                if a[0] in dropped_inners:
                    continue
                target_h = dropped_outers.get(a[0], a[0])
                new_tag = _remap_local_tag(a[1]) if isinstance(a[1], str) else a[1]
                new_steps.append((m, (target_h, new_tag, *a[2:]), kw))
                new_at.append(line)
                continue
        new_steps.append((m, a, kw))
        new_at.append(line)

    rebuilt = Schedule(
        schedule._first_source,
        target=schedule._target,
        sizes=dict(schedule._sizes),
        _layouts=dict(schedule._layouts) if schedule._layouts else None,
    )
    rebuilt._made_at = schedule._made_at
    try:
        return _replaying(rebuilt, new_steps, new_at)
    except Exception:  # noqa: BLE001
        return None


def _normalize_wait_for(wait_for: Any) -> list[Any]:
    """Normalize ``wait_for`` (``None``, single ``cl.Event``, or iterable) to list."""
    if wait_for is None:
        return []
    cl = sys.modules.get("pyopencl")
    if cl is not None and isinstance(wait_for, cl.Event):
        return [wait_for]
    if isinstance(wait_for, Iterable):
        return [ev for ev in wait_for if ev is not None]
    return [wait_for]


def _dedup_events(events: list[Any]) -> list[Any] | None:
    """Deduplicate OpenCL events preserving order; return ``None`` if empty."""
    if not events:
        return None
    if len(events) == 1:
        return events if events[0] is not None else None
    seen: set[Any] = set()
    unique: list[Any] = []
    for ev in events:
        if ev is None:
            continue
        try:
            if ev in seen:
                continue
            seen.add(ev)
        except TypeError:
            key = id(ev)
            if key in seen:
                continue
            seen.add(key)
        unique.append(ev)
    return unique or None


def _collect_events_from_value(value: Any, out: list[Any]) -> None:
    """Collect pending ``cla.Array.events`` from a device array, ``Rows``, or seq."""
    if isinstance(value, Rows):
        ev = getattr(value.values, "events", None)
        if ev:
            out.extend(ev)
        ev = getattr(value.offsets, "events", None)
        if ev:
            out.extend(ev)
        return
    if on_a_device(value):
        ev = getattr(value, "events", None)
        if ev:
            out.extend(ev)
        return
    if isinstance(value, tuple | list):
        for item in value:
            _collect_events_from_value(item, out)


def _collect_arg_events(arguments: Mapping[str, Any], out: list[Any]) -> None:
    """Collect pending ``cla.Array.events`` from all supplied arguments."""
    for value in arguments.values():
        _collect_events_from_value(value, out)


def _attach_output_event(
    supplied: Mapping[str, Any], results: Iterable[str], event: Any
) -> None:
    """Attach ``event`` via ``arr.add_event(event)`` onto every device output array."""
    if event is None:
        return
    for name in results:
        val = supplied.get(name)
        target = val.values if isinstance(val, Rows) else val
        if on_a_device(target) and event not in target.events:
            target.add_event(event)


def _build_compiled_signature(
    names: tuple[str, ...],
    source: Any,
    *,
    is_opencl: bool,
) -> Any:
    """Build an :class:`inspect.Signature` matching the compiled callable."""
    import inspect

    fn = getattr(source, "fn", None)
    if fn is None:
        inner = getattr(source, "_source", None)
        fn = getattr(inner, "fn", None)
    orig_params: Mapping[str, inspect.Parameter] = {}
    if fn is not None:
        try:
            orig_params = inspect.signature(fn).parameters
        except (TypeError, ValueError):
            orig_params = {}

    kind = (
        inspect.Parameter.KEYWORD_ONLY
        if is_opencl
        else inspect.Parameter.POSITIONAL_OR_KEYWORD
    )
    params: list[inspect.Parameter] = []
    if is_opencl:
        params.append(
            inspect.Parameter(
                "queue", inspect.Parameter.POSITIONAL_OR_KEYWORD, default=None
            )
        )
        params.append(
            inspect.Parameter(
                "wait_for", inspect.Parameter.POSITIONAL_OR_KEYWORD, default=None
            )
        )
    for name in names:
        orig = orig_params.get(name)
        params.append(
            inspect.Parameter(
                name,
                kind,
                default=(
                    orig.default
                    if orig is not None
                    else inspect.Parameter.empty
                ),
                annotation=(
                    orig.annotation
                    if orig is not None
                    else inspect.Parameter.empty
                ),
            )
        )
    if not is_opencl:
        params.append(
            inspect.Parameter(
                "wait_for", inspect.Parameter.KEYWORD_ONLY, default=None
            )
        )
    return inspect.Signature(params)


def _bind_positional_args(
    names: tuple[str, ...],
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
    display: str,
) -> Mapping[str, Any]:
    """Combine positional ``args`` (in ``names`` order) and ``kwargs``."""
    if not args:
        return kwargs
    if len(args) > len(names):
        raise TypeError(
            f"{display} takes at most {len(names)} positional arguments "
            f"({len(args)} given)"
        )
    bound: dict[str, Any] = {}
    for name, value in zip(names, args, strict=False):
        if name in kwargs:
            raise TypeError(f"{display} got multiple values for argument {name!r}")
        bound[name] = value
    bound.update(kwargs)
    return bound


def _positional_names(source: Any) -> tuple[str, ...]:
    """Positional parameter names of a generic source (excluding bound Const)."""
    import inspect

    fn = getattr(source, "fn", None)
    if fn is None:
        return ()
    bound_consts = getattr(source, "_const_values", ()) or ()
    sig = inspect.signature(fn)
    return tuple(
        p.name
        for p in sig.parameters.values()
        if p.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
        and p.name not in bound_consts
    )


def _normalize_checking_once(checking_once: Any) -> tuple[str, ...] | bool:
    """Normalize ``checking_once`` for ``Schedule.launch`` / ``LaunchPlan.launch``."""
    if checking_once is None or checking_once is False:
        return ()
    if checking_once is True:
        return True
    if isinstance(checking_once, str):
        return (checking_once,)
    if isinstance(checking_once, Iterable):
        names = tuple(dict.fromkeys(checking_once))
        for item in names:
            if not isinstance(item, str):
                raise TypeError(
                    "checking_once expects parameter name(s) as str, "
                    f"got {type(item).__name__}"
                )
        return names
    raise TypeError(
        "checking_once expects a bool, str, or iterable of str, "
        f"got {type(checking_once).__name__}"
    )


def _normalize_static_inputs(static_inputs: Any) -> tuple[str, ...] | str | bool:
    """Normalize ``static_inputs`` for ``Schedule.compiled`` / ``compile``."""
    if static_inputs is None or static_inputs is False:
        return ()
    if static_inputs is True:
        return True
    if isinstance(static_inputs, str):
        if static_inputs == "auto":
            return "auto"
        return (static_inputs,)
    if isinstance(static_inputs, Iterable):
        names = tuple(dict.fromkeys(static_inputs))
        for item in names:
            if not isinstance(item, str):
                raise TypeError(
                    "static_inputs expects parameter name(s) as str, 'auto', "
                    f"or bool, got {type(item).__name__}"
                )
        return names
    raise TypeError(
        "static_inputs expects a bool, 'auto', str, or iterable of str, "
        f"got {type(static_inputs).__name__}"
    )


def _apply_static_inputs(
    compiled_obj: Any,
    *,
    static_inputs: Any = (),
    checking_once: Any = (),
    auto_check_once: bool = False,
) -> Any:
    """Apply ``checking_once``, ``static_inputs``, and ``auto_check_once``."""
    once_key = _normalize_checking_once(checking_once)
    if once_key is True:
        compiled_obj = compiled_obj.checking_once()
    elif once_key:
        compiled_obj = compiled_obj.checking_once(*once_key)

    static_key = _normalize_static_inputs(static_inputs)
    if auto_check_once or static_key == "auto" or static_key is True:
        if hasattr(compiled_obj, "auto_checking_once"):
            compiled_obj = compiled_obj.auto_checking_once()
        elif hasattr(compiled_obj, "checking_once"):
            compiled_obj = compiled_obj.checking_once()
    elif static_key:
        if hasattr(compiled_obj, "with_static_inputs"):
            compiled_obj = compiled_obj.with_static_inputs(*static_key)
        elif hasattr(compiled_obj, "checking_once"):
            compiled_obj = compiled_obj.checking_once(*static_key)
    return compiled_obj


# {{{ ABA-safe weakref-evicted array/buffer cache


_CACHE_GEN_IDS = itertools.count(1)


class _LifetimeAnchor:
    """Weakrefable sentinel attached to non-weakrefable C buffer wrappers."""

    __slots__ = ("__weakref__",)


def _weakref_target_for_single(obj: Any) -> Any | None:
    """Return a weakrefable lifetime target bound to ``obj``, or ``None``."""
    try:
        weakref.ref(obj)
        return obj
    except TypeError:
        pass
    anchor = getattr(obj, "_loopty_weak_anchor", None)
    if isinstance(anchor, _LifetimeAnchor):
        return anchor
    anchor = _LifetimeAnchor()
    try:
        setattr(obj, "_loopty_weak_anchor", anchor)
    except (AttributeError, TypeError):
        return None
    return anchor


def _extract_lifetime_targets(owners: Sequence[Any]) -> tuple[Any, ...] | None:
    """Extract weakrefable lifetime targets for ``owners`` (``None`` if unsafe).

    Unwraps ``Rows``, ``Arr``, NumPy views (via ``.base``), and OpenCL device
    arrays (via ``base_data`` / ``associated_memobject``). If any backing object
    supports neither ``weakref`` nor attribute anchoring, returns ``None`` so
    the cache refuses to store an ABA-vulnerable immortal entry.
    """
    from loopty.ir.arr import Arr

    targets: list[Any] = []
    seen_ids: set[int] = set()

    def _add_target(candidate: Any) -> bool:
        tgt = _weakref_target_for_single(candidate)
        if tgt is None:
            return False
        tid = id(tgt)
        if tid not in seen_ids:
            seen_ids.add(tid)
            targets.append(tgt)
        return True

    def _visit(obj: Any) -> bool:
        if obj is None:
            return True
        if isinstance(obj, Rows):
            return _visit(obj.values) and _visit(obj.offsets)
        if isinstance(obj, Arr):
            if not _visit(obj.numpy()):
                return False
            if obj.is_ragged:
                return _visit(obj.offsets)
            return True
        if isinstance(obj, np.ndarray):
            base = obj.base if isinstance(obj.base, np.ndarray) else obj
            return _add_target(base)
        base_data = getattr(obj, "base_data", None)
        if base_data is not None:
            if not _add_target(base_data):
                return False
            parent = getattr(base_data, "associated_memobject", None)
            if parent is not None and not _add_target(parent):
                return False
            return True
        return _add_target(obj)

    for owner in owners:
        if not _visit(owner):
            return None
    if not targets:
        return None
    return tuple(targets)


class _WeakCacheRecord:
    """One generation-tagged entry in :class:`_WeakKeyArrayCache`."""

    __slots__ = ("finalizers", "gen", "refs", "value")

    def __init__(
        self,
        gen: int,
        value: Any,
        refs: tuple[weakref.ref[Any], ...],
        finalizers: tuple[weakref.finalize, ...],
    ) -> None:
        self.gen = gen
        self.value = value
        self.refs = refs
        self.finalizers = finalizers

    def detach(self) -> None:
        for fin in self.finalizers:
            fin.detach()


def _evict_weak_cache_entry(
    cache_ref: weakref.ref[_WeakKeyArrayCache], key: Any, gen: int
) -> None:
    """Finalizer callback that evicts ``key`` only if generation ``gen`` matches."""
    cache = cache_ref()
    if cache is None:
        return
    cache._evict_if_gen(key, gen)


class _WeakKeyArrayCache:
    """Thread-safe, ABA-proof cache evicted automatically via ``weakref.finalize``.

    Entries are keyed by any hashable ``key`` (including raw device buffer
    pointers like ``cl_mem.int_ptr`` or NumPy ``data`` addresses) and tied to
    the lifetimes of their underlying array/buffer ``owners``. When any owner is
    garbage-collected, its ``weakref.finalize`` callback immediately removes the
    entry (guarded by a monotonic generation ID so delayed finalizers can never
    evict a newer entry that reused the same pointer under LIFO recycling).
    """

    def __init__(self, max_entries: int = 256) -> None:
        self._max_entries = max(1, int(max_entries))
        self._entries: OrderedDict[Any, _WeakCacheRecord] = OrderedDict()
        self._lock = threading.RLock()

    def _evict_if_gen(self, key: Any, gen: int) -> None:
        with self._lock:
            rec = self._entries.get(key)
            if rec is not None and rec.gen == gen:
                self._entries.pop(key, None)
                rec.detach()

    def get(self, key: Any, *, owners: Sequence[Any] = ()) -> Any:
        """Return the cached value for ``key`` if all backing owners are still live."""
        with self._lock:
            rec = self._entries.get(key)
            if rec is None:
                return None
            live = tuple(ref() for ref in rec.refs)
            if any(obj is None for obj in live):
                self._entries.pop(key, None)
                rec.detach()
                return None
            if owners:
                cur_targets = _extract_lifetime_targets(owners)
                if (
                    cur_targets is None
                    or len(cur_targets) != len(live)
                    or any(a is not b for a, b in zip(cur_targets, live, strict=True))
                ):
                    self._entries.pop(key, None)
                    rec.detach()
                    return None
            self._entries.move_to_end(key)
            return rec.value

    def set(self, key: Any, value: Any, *, owners: Sequence[Any]) -> bool:
        """Store ``value`` at ``key`` bound to ``owners``; return False if unsafe."""
        targets = _extract_lifetime_targets(owners)
        if targets is None:
            return False
        cache_ref = weakref.ref(self)
        gen = next(_CACHE_GEN_IDS)
        refs = tuple(weakref.ref(t) for t in targets)
        finalizers = tuple(
            weakref.finalize(t, _evict_weak_cache_entry, cache_ref, key, gen)
            for t in targets
        )
        rec = _WeakCacheRecord(gen, value, refs, finalizers)
        with self._lock:
            old = self._entries.pop(key, None)
            if old is not None:
                old.detach()
            self._entries[key] = rec
            self._entries.move_to_end(key)
            while len(self._entries) > self._max_entries:
                _, evicted = self._entries.popitem(last=False)
                evicted.detach()
        return True

    def invalidate(self, owner: Any) -> int:
        """Evict every entry tied to ``owner`` and return how many were removed."""
        targets = _extract_lifetime_targets((owner,))
        if not targets:
            return 0
        target_ids = {id(t) for t in targets}
        removed = 0
        with self._lock:
            for key in list(self._entries):
                rec = self._entries[key]
                if any(
                    (obj := ref()) is None or id(obj) in target_ids
                    for ref in rec.refs
                ):
                    self._entries.pop(key, None)
                    rec.detach()
                    removed += 1
        return removed

    def clear(self) -> None:
        """Evict all entries and detach all finalizers."""
        with self._lock:
            for rec in self._entries.values():
                rec.detach()
            self._entries.clear()

    def __len__(self) -> int:
        with self._lock:
            dead = [
                key
                for key, rec in self._entries.items()
                if any(ref() is None for ref in rec.refs)
            ]
            for key in dead:
                rec = self._entries.pop(key, None)
                if rec is not None:
                    rec.detach()
            return len(self._entries)

    def __contains__(self, key: Any) -> bool:
        return self.get(key) is not None


# }}}


@dataclass
class _CompiledCore:
    """Shareable compiled state cached weakly per OpenCL context."""

    term: Any
    lowering: Any
    target: str
    plan: Any
    offsets_args: dict[str, str]
    kernel: Any
    executor: Any
    device: Any
    build_info: Any = None
    resplit_applied: bool = False
    variants: dict[tuple[Any, ...], Any] = field(default_factory=dict)
    pads: dict[np.dtype, Any] = field(default_factory=dict)
    fixed_device: dict[tuple[Any, ...], dict[str, Any]] = field(default_factory=dict)
    lock: threading.RLock = field(default_factory=threading.RLock)


def _inner_context(context: Any) -> Any:
    """Return a distinct Python wrapper to the same C ``cl_context``."""
    ptr = getattr(context, "int_ptr", None)
    from_ptr = getattr(type(context), "from_int_ptr", None)
    if ptr is not None and callable(from_ptr):
        return from_ptr(ptr, retain=True)
    return context


#: Lock protecting :data:`_CONTEXT_CACHE`.
_CONTEXT_CACHE_LOCK = threading.RLock()

#: Weak per-OpenCL-context cache of compiled cores.
_CONTEXT_CACHE: weakref.WeakKeyDictionary[Any, dict[Any, _CompiledCore]] = (
    weakref.WeakKeyDictionary()
)


def _context_bucket(context: Any) -> dict[Any, _CompiledCore]:
    """Per-context cache bucket keyed weakly on ``context``."""
    with _CONTEXT_CACHE_LOCK:
        bucket = _CONTEXT_CACHE.get(context)
        if bucket is None:
            bucket = {}
            _CONTEXT_CACHE[context] = bucket
        return bucket


def _context_cache_key(
    obj: Any, plan: Any, term: Any, device: Any
) -> tuple[Any, ...] | None:
    """Deterministic per-context cache key for an OpenCL schedule or LaunchPlan."""
    from loopty.backends import build_cache
    from loopty.schedule import Schedule

    dev_id = (
        (_device_cache_key(device) or id(device)) if device is not None else None
    )
    term_digest = build_cache.digest(term)
    if term_digest is None:
        return None
    if plan is not None:
        return (
            "plan",
            term_digest,
            obj.key if isinstance(obj, Schedule) else "",
            tuple(sorted(obj._layouts.items())) if isinstance(obj, Schedule) else (),
            plan.code,
            dev_id,
        )
    if isinstance(obj, Schedule):
        return (
            "schedule",
            term_digest,
            obj.key,
            tuple(sorted(obj._layouts.items())),
            dev_id,
        )
    return ("term", term_digest, dev_id)


def _cross_check(obj: Any, kernel: Any, target: str, device: Any) -> Any:
    """What to run before the first call, if ``LOOPTY_CROSS_CHECK=1`` asks for it."""
    if not cross_check_asked():
        return None
    from loopty.backends.cross_check import InUse, at_first_call
    from loopty.schedule import Schedule

    schedule = obj if isinstance(obj, Schedule) else Schedule(obj, target=target)
    if target == "opencl":
        from loopty.backends.known_faults import device_of

        return at_first_call(schedule, InUse("opencl", device_of(device).title))
    from loopty.backends.toolchain import compiler_workarounds

    options = kernel.default_entrypoint.options.build_options or ()
    flags = ("-std=c99", "-O3", "-fPIC", *compiler_workarounds("gcc"), *options)
    return at_first_call(schedule, InUse("c", "gcc", tuple(dict.fromkeys(flags))))


class Compiled:
    """A kernel built once, called on arrays where they are."""

    def __init__(self, obj: Any, queue: Any = None) -> None:
        from loopty.backends.device_contract import CallContract
        from loopty.backends.executor import (
            ArgumentPlan,
            _entry_offsets,
            _resolve,
            for_device,
        )
        from loopty.backends.names import executor as safe_executor
        from loopty.pipeline.launches import LaunchPlan
        from loopty.verify.decided import basis_of
        from loopty.verify.isl_reading import declining

        plan = obj if isinstance(obj, LaunchPlan) else None
        if plan is not None:
            obj = plan._checked_schedule()
        with declining():
            term, kernel, lowering, target = _resolve(obj)
            if plan is not None:
                kernel = plan._unit
        names = [name for name, _ in term.params]
        if "wait_for" in names:
            raise TypeError(
                f"{term.name} has a parameter called wait_for, which a compiled "
                "call keeps for the events it waits for. Rename the parameter"
            )
        if target == "opencl" and "queue" in names:
            raise TypeError(
                f"{term.name} has a parameter called queue, which a compiled "
                "OpenCL call keeps for the command queue. Rename the parameter"
            )
        self._source = obj
        #: What the build rests on that is not proved, and what was waived.
        self.basis = basis_of(obj, checked_by_calls=True)
        self._term = term
        self._lowering = lowering
        self._target = target
        self._plan = ArgumentPlan(term, lowering)
        self._offsets_args = _entry_offsets(term, lowering)
        #: What a call at a set of sizes needs beside its arrays, by the sizes
        self._sized: dict[tuple[Any, ...], dict[str, Any]] = {}
        #: A C program's executor with its arrays on the heap, by the arrays
        self._heaps: dict[frozenset[str], Any] = {}
        self._pads: dict[np.dtype, Any] = {}
        self._variants: dict[tuple[Any, ...], Any] = {}
        #: ABA-safe weakref-evicted layout-check cache for host calls.
        self._checked_cache: _WeakKeyArrayCache = _WeakKeyArrayCache(max_entries=64)
        #: Static input parameter names declared via ``static_inputs=...``.
        self._static_inputs: frozenset[str] = frozenset()
        #: Whether :class:`SlowCall` was issued; shared with a copy.
        self._said_slow = [False]
        self._tls = threading.local()
        if target == "opencl":
            if queue is None:
                raise TypeError(
                    f"{self._display()} runs on an OpenCL device, and a compiled "
                    "call needs a context or queue: compiled(queue) or "
                    "compiled(context), with a pyopencl.CommandQueue or "
                    "pyopencl.Context"
                )
            bound_queue, context, device = _resolve_opencl_binding(queue)
            self._queue = bound_queue
            self._context = context
            self._device = device
            cache_key = _context_cache_key(obj, plan, term, device)
            fresh_core = False
            with _CONTEXT_CACHE_LOCK:
                bucket = _context_bucket(context) if cache_key is not None else None
                core = bucket.get(cache_key) if bucket is not None else None
                if core is None:
                    fresh_core = True
                    exec_ctx = _inner_context(context)
                    built_kernel = for_device(
                        _with_auto_offsets(kernel, lowering), lowering, device
                    )
                    built_executor = safe_executor(built_kernel, exec_ctx)
                    info = self._build(built_executor)
                    if info is not None and device is not None:
                        _record_preferred_wg_multiple(info, device)
                    # WORK_GROUP_SIZE safeguard: never crash with
                    # INVALID_WORK_GROUP_SIZE
                    resplit_applied = False
                    if plan is None and device is not None and info is not None:
                        cur_source = obj
                        for _ in range(4):
                            max_wg = _query_kernel_max_wg(info, device)
                            req_wg = _static_local_wg_size(built_kernel)
                            if max_wg is None or req_wg is None or req_wg <= max_wg:
                                break
                            rebuilt = _resplit_schedule_for_wg(cur_source, max_wg)
                            if rebuilt is None:
                                break
                            resplit_applied = True
                            cur_source = rebuilt
                            with declining():
                                term, kernel, lowering, _t = _resolve(cur_source)
                            built_kernel = for_device(
                                _with_auto_offsets(kernel, lowering), lowering, device
                            )
                            built_executor = safe_executor(built_kernel, exec_ctx)
                            info = self._build(built_executor)
                            self._term = term
                            self._lowering = lowering
                            self._plan = ArgumentPlan(term, lowering)
                            self._offsets_args = _entry_offsets(term, lowering)
                    core = _CompiledCore(
                        term=self._term,
                        lowering=self._lowering,
                        target=target,
                        plan=self._plan,
                        offsets_args=self._offsets_args,
                        kernel=built_kernel,
                        executor=built_executor,
                        device=device,
                        build_info=info,
                        resplit_applied=resplit_applied,
                    )
                    if cache_key is not None and bucket is not None:
                        bucket[cache_key] = core
                else:
                    self._term = core.term
                    self._lowering = core.lowering
                    self._plan = core.plan
                    self._offsets_args = core.offsets_args
            self._core: _CompiledCore | None = core
            self._lock = core.lock
            self._kernel = core.kernel
            self._executor = core.executor
            self._variants = core.variants
            self._pads = core.pads
            self._resplit_applied = core.resplit_applied
            self._build_info = core.build_info
            if fresh_core:
                from loopty.perf.cost_model import emit_perf_warnings_for_kernel

                emit_perf_warnings_for_kernel(
                    core.kernel,
                    target=target,
                    device=device,
                    kernel_name=self._term.name,
                    stacklevel=3,
                )
        else:
            if queue is not None:
                raise TypeError(
                    f"{self._display()} is a C schedule and runs on the host, "
                    "where no queue is needed: compiled(). Retarget it to run on "
                    "the queue's device: schedule.retarget('opencl').compiled(queue)"
                )
            self._queue = None
            self._context = None
            self._device = None
            self._core = None
            self._lock = threading.RLock()
            self._kernel = kernel
            self._executor = None
            self._resplit_applied = False
            self._build_info = None
            if not term.temporaries:
                self._executor = safe_executor(kernel)
                self._build(self._executor)
            else:
                # The arrays a call moves off the stack are all of them unless
                # one is empty at its sizes: that build is made now, once.
                from loopty.backends.lower import movable_temporaries

                self._heap(frozenset(movable_temporaries(kernel, term)), None)
        #: What ``LOOPTY_CROSS_CHECK=1`` runs before the first call.
        self._before_first = _cross_check(obj, self._kernel, target, self._device)
        self._contract = CallContract(dict(self._term.params), self._queue)
        self._find_probes()
        if target == "opencl" and self._core is not None:
            # ``_find_probes()`` queries isl sets on ``self._term``, which can
            post_key = _context_cache_key(obj, plan, self._term, self._device)
            if post_key is not None:
                with _CONTEXT_CACHE_LOCK:
                    _context_bucket(self._context).setdefault(post_key, self._core)

    def _find_probes(self) -> None:
        """Find now what every call asks of its sizes, the same at every size."""
        from loopty.verify.isl_quota import IslQuotaExceeded, isl_quota
        from loopty.verify.isl_reading import declining
        from loopty.verify.refusal import walk_of

        term = self._term
        with declining():
            try:
                with isl_quota(label="compiled.find_probes"):
                    walk_of(term).find_probes()
            except IslQuotaExceeded:
                pass
            for attr, label in (
                ("access_check_sizes", "compiled.find_probes.access_check_sizes"),
                ("subscript_spans", "compiled.find_probes.subscript_spans"),
                ("condition_spans", "compiled.find_probes.condition_spans"),
            ):
                try:
                    with isl_quota(label=label):
                        getattr(term, attr)
                except Exception:  # noqa: BLE001 - raised again where a call asks it
                    pass

    def _copy(self, **changes: Any) -> Compiled:
        """This call, sharing its build, with ``changes`` to its attributes."""
        other = object.__new__(Compiled)
        other.__dict__.update(self.__dict__)
        other.__dict__.update(changes)
        other._checked_cache = _WeakKeyArrayCache(max_entries=64)
        other._tls = threading.local()
        return other

    def _display(self) -> str:
        from loopty.schedule import Schedule

        if isinstance(self._source, Schedule):
            return repr(self._source)
        return self._term.name

    def _build(self, executor: Any) -> Any:
        """Generate and build the code now, where every argument's dtype is known."""
        from loopty.backends.executor import _quiet_parameter_finder
        from loopty.verify.isl_reading import declining
        from loopty.verify.refusal import naming_the_fix

        if getattr(executor, "has_runtime_typed_args", True):
            return None
        with declining(), naming_the_fix(self._lowering), _quiet_parameter_finder():
            return executor.translation_unit_info(executor.arg_to_dtype({}))

    def __repr__(self) -> str:
        if self._device is not None:
            where = f"on {self._device.name.strip()}"
        elif self._context is not None:
            where = "on OpenCL"
        else:
            where = "on the host"
        once = sorted(self._contract.once)
        checking = f", checking {', '.join(once)} once per buffer" if once else ""
        return f"<compiled {self._display()} {where}{checking}>"


    @property
    def last_event(self) -> Any:
        """The OpenCL event of the calling thread's last launch (``None`` on C)."""
        return getattr(self._tls, "last_event", None)

    @last_event.setter
    def last_event(self, value: Any) -> None:
        self._tls.last_event = value

    @property
    def queue(self) -> Any:
        """Default queue to enqueue on; ``None`` for C or context-bound calls."""
        return self._queue

    @property
    def context(self) -> Any:
        """The OpenCL context the call was compiled for; ``None`` for a C call."""
        return self._context

    @property
    def target(self) -> str:
        """``"opencl"`` or ``"c"``: where the call runs."""
        return self._target

    @property
    def dtypes(self) -> dict[str, np.dtype]:
        """The dtype the kernel reads each array argument as, by name."""
        from loopty.ir.term import ArrType

        return {
            name: self._plan.dtypes[name]
            for name, typ in self._plan.types.items()
            if isinstance(typ, ArrType) and name in self._plan.dtypes
        }

    @property
    def offsets_dtypes(self) -> dict[str, np.dtype]:
        """The dtype the kernel reads where each ragged argument's rows start in."""
        return {
            name: self._plan.dtypes[offsets]
            for name, offsets in self._lowering.ragged.items()
            if name in self._plan.types and offsets in self._plan.dtypes
        }

    @property
    def static_inputs(self) -> frozenset[str]:
        """Parameter names declared static / checked once per live buffer."""
        return self._static_inputs | self._contract.once

    def checking_once(self, *names: str) -> Compiled:
        """This call, checking ``names`` on first use of each buffer only."""
        known = [
            name for name in self._plan.names if self._contract.properties(name)
        ]
        names = names or tuple(known)
        unknown = [name for name in names if name not in known]
        if unknown:
            raise ValueError(
                f"{unknown[0]} is not an argument of {self._term.name} whose values "
                "a call checks; those are "
                + (", ".join(known) if known else "none")
            )
        return self._copy(_contract=self._contract.checking_once(names))

    def with_static_inputs(self, *names: str) -> Compiled:
        """Return a copy treating ``names`` as static (checked once per buffer)."""
        valid = set(self._plan.names)
        unknown = [n for n in names if n not in valid]
        if unknown:
            raise ValueError(
                f"{unknown[0]!r} is not a parameter of {self._term.name}; "
                f"parameters are {', '.join(self._plan.names)}"
            )
        written = set(self._lowering.results)
        bad_written = [
            n for n in names if n in written and self._contract.properties(n)
        ]
        if bad_written:
            raise ValueError(
                f"{bad_written[0]!r} is written by {self._term.name} and cannot "
                "be declared in static_inputs"
            )
        checked = tuple(
            dict.fromkeys(n for n in names if self._contract.properties(n))
        )
        new_contract = (
            self._contract.checking_once(checked) if checked else self._contract
        )
        return self._copy(
            _contract=new_contract,
            _static_inputs=self._static_inputs | frozenset(names),
        )

    def auto_checking_once(self) -> Compiled:
        """Automatically memoize value checks for all read-only checked inputs."""
        written = set(self._lowering.results)
        ro_checked = tuple(
            name
            for name in self._plan.names
            if name not in written and self._contract.properties(name)
        )
        if not ro_checked:
            return self
        return self._copy(
            _contract=self._contract.checking_once(ro_checked),
            _static_inputs=self._static_inputs | frozenset(ro_checked),
        )

    @property
    def contract(self) -> tuple[str, ...]:
        """The argument contract, a line per argument whose values a call checks."""
        return tuple(
            f"{fact.statement} ({fact.status.value})" for fact in self.facts()
        )

    def facts(self) -> list[Any]:
        """The argument contract as ledger facts, one per argument checked."""
        from lanky.ledger import Fact, Status, fact_id

        from loopty.schedule import Schedule, definition_of

        rows = []
        where = "on the device" if self._context is not None else "on the host"
        for name in self._plan.names:
            properties = self._contract.properties(name)
            if not properties:
                continue
            once = name in self._contract.once
            how = (
                "checked on first use of this buffer, assumed unchanged since"
                if once
                else f"checked {where} at every call"
            )
            if isinstance(self._source, Schedule):
                identifier = self._source.fact_id("argument", detail=name)
                at = self._source.where
            else:
                identifier = fact_id(
                    "argument", **definition_of(self._source, self._term), detail=name
                )
                at = self._term.where
            rows.append(
                Fact(
                    id=identifier,
                    kind="argument",
                    statement=f"{name}: {', '.join(properties)}, {how}",
                    status=Status.ASSUMED if once else Status.TESTED,
                    decided_by=None if once else "contract",
                    provenance={"target": self._target, "once": once},
                    where=at,
                    owner=self._term.name,
                )
            )
        return rows


    def _resolve_call_queue(self, queue: Any, supplied: Mapping[str, Any]) -> Any:
        """Resolve the OpenCL ``CommandQueue`` for a call and validate its context."""
        if self._context is None:
            if queue is not None:
                raise TypeError(
                    f"{self._display()} runs on the host and does not accept queue="
                )
            return None
        if queue is not None:
            if not hasattr(queue, "context"):
                raise TypeError(
                    "an OpenCL call expects a pyopencl.CommandQueue for queue=, "
                    f"got {type(queue).__name__}"
                )
            q_ctx = queue.context
            if q_ctx != self._context:
                raise TypeError(
                    "the queue passed to this compiled call belongs to another "
                    "OpenCL context than the one it was compiled for"
                )
            return queue
        if self._queue is not None:
            return self._queue
        for value in supplied.values():
            arr = value.values if isinstance(value, Rows) else value
            if on_a_device(arr):
                q = getattr(arr, "queue", None)
                if q is not None:
                    if q.context != self._context:
                        raise TypeError(
                            "the device array's queue belongs to another OpenCL "
                            "context than the one this call was compiled for"
                        )
                    return q
        raise TypeError(
            f"{self._display()} was compiled with an OpenCL Context and no "
            "default queue: pass queue=... or device arrays with an attached queue"
        )

    def _variant_executor(
        self,
        strided_ranks: tuple[tuple[str, int], ...],
        offset_dtypes: tuple[tuple[str, np.dtype], ...],
        index_dtypes: tuple[tuple[str, np.dtype], ...],
        base_executor: Any,
        base_kernel: Any,
        *,
        heap_key: frozenset[str] = frozenset(),
    ) -> Any:
        """Return the cached executor for strided, offset, and index dtype variants."""
        from loopty.backends.names import executor as safe_executor

        if not strided_ranks and not offset_dtypes and not index_dtypes:
            return base_executor
        vkey: tuple[Any, ...] = (strided_ranks, offset_dtypes, index_dtypes)
        if heap_key:
            vkey = (*vkey, heap_key)
        with self._lock:
            found = self._variants.get(vkey)
            if found is not None:
                return found
            variant_kernel = _with_variant(
                base_kernel, strided_ranks, offset_dtypes, index_dtypes
            )
            if self._context is not None:
                ex = safe_executor(variant_kernel, _inner_context(self._context))
            else:
                ex = safe_executor(variant_kernel)
            self._build(ex)
            self._variants[vkey] = ex
            return ex

    @property
    def __signature__(self) -> Any:
        """Signature matching the underlying ``@kernel`` parameters."""
        return _build_compiled_signature(
            self._plan.names, self._source, is_opencl=self._context is not None
        )

    def __call__(
        self, /, *args: Any, queue: Any = None, wait_for: Any = None, **arguments: Any
    ) -> dict[str, Any]:
        """Invoke the compiled kernel and return the outputs.

        On host targets (``target="c"``), accepts positional arguments matching
        the ``@kernel`` parameter order as well as keyword arguments. On OpenCL
        targets, an optional leading positional ``queue`` (and ``wait_for``) may
        be passed before keyword arguments.
        """
        if self._context is None:
            if queue is not None and "queue" in self._plan.names:
                if "queue" in arguments:
                    raise TypeError(
                        f"{self._term.name} got multiple values for argument 'queue'"
                    )
                arguments["queue"] = queue
                queue = None
            if args:
                arguments = _bind_positional_args(
                    self._plan.names, args, arguments, self._term.name
                )
        else:
            if len(args) > 2:
                raise TypeError(
                    f"{self._term.name} on OpenCL takes at most 2 positional "
                    f"arguments (queue, wait_for), got {len(args)}"
                )
            if len(args) >= 1:
                if queue is not None:
                    raise TypeError(
                        f"{self._term.name} got multiple values for argument 'queue'"
                    )
                queue = args[0]
            if len(args) >= 2:
                if wait_for is not None:
                    raise TypeError(
                        f"{self._term.name} got multiple values for argument 'wait_for'"
                    )
                wait_for = args[1]
        return self._invoke(
            queue,
            wait_for,
            arguments,
            skip_contract=False,
            auto_events=False,
            return_outputs=True,
        )

    def launch(
        self,
        queue: Any,
        *args: Any,
        wait_for: Any = None,
        checking_once: Any = (),
        auto_events: bool = True,
        **kwargs: Any,
    ) -> Any:
        """Enqueue the kernel on ``queue`` and return the ``cl.Event`` directly."""
        once_key = _normalize_checking_once(checking_once)
        if once_key != ():
            with self._lock:
                by_once = self.__dict__.get("_launch_once_cache")
                if by_once is None:
                    by_once = {}
                    self._launch_once_cache = by_once
                target = by_once.get(once_key)
                if target is None:
                    target = (
                        self.checking_once()
                        if once_key is True
                        else self.checking_once(*once_key)
                    )
                    by_once[once_key] = target
            event = target.launch(
                queue, *args, wait_for=wait_for, auto_events=auto_events, **kwargs
            )
            self.last_event = target.last_event
            return event
        arguments = _bind_positional_args(
            self._plan.names, args, kwargs, self._term.name
        )
        return self._invoke(
            queue,
            wait_for,
            arguments,
            skip_contract=False,
            auto_events=auto_events,
            return_outputs=False,
        )

    def _invoke(
        self,
        queue: Any,
        wait_for: Any,
        arguments: Mapping[str, Any],
        *,
        skip_contract: bool = False,
        auto_events: bool = False,
        return_outputs: bool = True,
        _trace_spec: str = "",
        _trace_contract_override: Mapping[str, Any] | None = None,
        _extra_sizes: Mapping[str, int] | None = None,
    ) -> Any:
        from loopty.backends.executor import _quiet_parameter_finder
        from loopty.backends.hooks import ACTIVE_LAUNCH_OBSERVER, CONTRACT_SINK
        from loopty.ir.contract import check_arguments, resolve_sizes
        from loopty.verify.isl_reading import declining
        from loopty.verify.refusal import naming_the_fix

        if self._before_first is not None:
            before, self._before_first = self._before_first, None
            before()
        tracer = ACTIVE_LAUNCH_OBSERVER.get()
        t_start_ns = time.perf_counter_ns() if tracer is not None else 0
        contract_check_ms = 0.0
        checked_args: tuple[str, ...] = ()
        unchecked_args: tuple[str, ...] = ()

        term, lowering = self._term, self._lowering
        q = self._resolve_call_queue(queue, arguments)
        run_q = q
        if tracer is not None and self._context is not None and q is not None:
            run_q = tracer.profiling_queue_for(q)
        launch_wait: list[Any] = _normalize_wait_for(wait_for)
        if auto_events and self._context is not None:
            _collect_arg_events(arguments, launch_wait)
        if run_q is not q and q is not None:
            import pyopencl as cl

            launch_wait.append(cl.enqueue_marker(q))
        supplied = self._supplied(arguments, run_q, launch_wait)
        layout_info = None if skip_contract else self._layout_key(supplied)
        key, key_owners = layout_info if layout_info is not None else (None, ())
        cached = (
            self._checked_cache.get(key, owners=key_owners)
            if key is not None
            else None
        )
        strided_ranks: tuple[tuple[str, int], ...] = ()
        offset_dtypes: tuple[tuple[str, np.dtype], ...] = ()
        index_dtypes: tuple[tuple[str, np.dtype], ...] = ()
        if cached is not None:
            # The checks read nothing but what the key holds, and passed on it.
            sizes, strided_ranks, offset_dtypes, index_dtypes = cached
        else:
            strided_ranks, offset_dtypes, index_dtypes = self._require_layout(supplied)
            if not skip_contract:
                wide_indices = frozenset(
                    name
                    for name, dt in index_dtypes
                    if dt == np.dtype(np.int64)
                )
                call_wait = _dedup_events(launch_wait)
                contract_call = (
                    self._contract.for_call(
                        queue=run_q, wait_for=call_wait, wide_indices=wide_indices
                    )
                    if wide_indices
                    else self._contract.for_call(queue=run_q, wait_for=call_wait)
                )
                if tracer is not None:
                    sink: dict[str, Any] = {}
                    tok = CONTRACT_SINK.set(sink)
                    tc0 = time.perf_counter()
                    try:
                        check_arguments(
                            dict(term.params),
                            supplied,
                            self._offsets_args,
                            written=lowering.results,
                            deferred_counts=term.deferred_counts,
                            checks=contract_call,
                        )
                    finally:
                        contract_check_ms = (time.perf_counter() - tc0) * 1e3
                        CONTRACT_SINK.reset(tok)
                    checked_args = sink.get("checked_args", ())
                    unchecked_args = sink.get("unchecked_args", ())
                else:
                    check_arguments(
                        dict(term.params),
                        supplied,
                        self._offsets_args,
                        written=lowering.results,
                        deferred_counts=term.deferred_counts,
                        checks=contract_call,
                    )
            sizes = resolve_sizes(dict(term.params), supplied)
            if key is not None and key_owners:
                self._checked_cache.set(
                    key,
                    (sizes, strided_ranks, offset_dtypes, index_dtypes),
                    owners=key_owners,
                )
        if _extra_sizes:
            # After the cache, whose key has the shapes: two sizes can share one.
            sizes = {**_extra_sizes, **sizes}
        sized = self._sized_at(sizes, supplied, run_q)
        if sized["refusal"] is _NEEDS_VALUES:
            self._say_slow(sized, sizes)
            self._refuse_on_values(supplied, sized=sized, sizes=sizes)
        if sized.get("empty_launch"):
            effective_wait = _dedup_events(launch_wait)
            if self._context is not None:
                import pyopencl as cl

                event = cl.enqueue_marker(run_q, wait_for=effective_wait)
                if run_q is not q and q is not None and event is not None:
                    cl.enqueue_marker(q, wait_for=[event])
                self.last_event = event
            else:
                event = None
                self.last_event = None
            if auto_events and self._context is not None and event is not None:
                _attach_output_event(supplied, lowering.results, event)
            if tracer is not None:
                t_end_ns = time.perf_counter_ns()
                if _trace_contract_override is not None:
                    contract_check_ms = float(
                        _trace_contract_override.get(
                            "contract_check_ms", contract_check_ms
                        )
                    )
                    checked_args = tuple(
                        _trace_contract_override.get("checked_args", checked_args)
                    )
                    unchecked_args = tuple(
                        _trace_contract_override.get("unchecked_args", unchecked_args)
                    )
                tracer.on_launch(
                    kernel_name=term.name,
                    source=self._source,
                    trace_spec=_trace_spec,
                    supplied=supplied,
                    base_kernel=sized.get("kernel") or self._kernel,
                    sizes=sizes,
                    call={},
                    is_device=self._context is not None,
                    host_start_ns=t_start_ns,
                    host_end_ns=t_end_ns,
                    contract_check_ms=contract_check_ms,
                    checked_args=checked_args,
                    unchecked_args=unchecked_args,
                    event=event,
                )
            if return_outputs:
                return {name: supplied[name] for name in lowering.results}
            return event
        call, flags = self._call(supplied, sized, run_q, launch_wait)
        base_executor = sized.get("executor") or self._executor
        base_kernel = sized.get("kernel") or self._kernel
        if _extra_sizes and base_kernel is not None:
            entry_args = base_kernel.default_entrypoint.arg_dict
            for sname, sval in sizes.items():
                if sname in entry_args and sname not in call:
                    call[sname] = sval
        heap_key = frozenset(sized.get("heap", ()))
        executor = self._variant_executor(
            strided_ranks,
            offset_dtypes,
            index_dtypes,
            base_executor,
            base_kernel,
            heap_key=heap_key,
        )
        effective_wait = _dedup_events(launch_wait)
        with declining(), naming_the_fix(lowering), _quiet_parameter_finder():
            if self._context is not None:
                from loopty.backends.executor import _adapt_vectorized_opencl_call

                adapted_call, _orig_shapes = _adapt_vectorized_opencl_call(
                    base_kernel, call, sizes=sizes
                )
                event, _out = executor(
                    run_q, wait_for=effective_wait, **adapted_call
                )
                if run_q is not q and q is not None and event is not None:
                    import pyopencl as cl

                    cl.enqueue_marker(q, wait_for=[event])
                self.last_event = event
            else:
                executor(**call)
                event = None
                self.last_event = None
        if lowering.checks:
            if self._context is not None and event is not None:
                event.wait()
            for flag, message in lowering.checks.items():
                held = flags[flag]
                raised = held.get(queue=run_q) if self._context is not None else held
                if np.asarray(raised).reshape(-1)[0]:
                    # A checked point of a program: the statements after it did not
                    # run, as natively.
                    raise ValueError(message)
        if auto_events and self._context is not None and event is not None:
            _attach_output_event(supplied, lowering.results, event)
        if tracer is not None:
            t_end_ns = time.perf_counter_ns()
            if _trace_contract_override is not None:
                contract_check_ms = float(
                    _trace_contract_override.get("contract_check_ms", contract_check_ms)
                )
                checked_args = tuple(
                    _trace_contract_override.get("checked_args", checked_args)
                )
                unchecked_args = tuple(
                    _trace_contract_override.get("unchecked_args", unchecked_args)
                )
            tracer.on_launch(
                kernel_name=term.name,
                source=self._source,
                trace_spec=_trace_spec,
                supplied=supplied,
                base_kernel=base_kernel,
                sizes=sizes,
                call=call,
                is_device=self._context is not None,
                host_start_ns=t_start_ns,
                host_end_ns=t_end_ns,
                contract_check_ms=contract_check_ms,
                checked_args=checked_args,
                unchecked_args=unchecked_args,
                event=event,
            )
        if return_outputs:
            return {name: supplied[name] for name in lowering.results}
        return event

    def _layout_key(
        self, supplied: Mapping[str, Any]
    ) -> tuple[tuple[Any, ...], tuple[Any, ...]] | None:
        """What the checks of a host call read, paired with backing array owners."""
        from loopty.ir.term import ArrType

        if self._context is not None:
            return None
        parts: list[Any] = []
        owners: list[Any] = []
        for name, value in supplied.items():
            if isinstance(value, np.ndarray):
                typ = self._plan.types.get(name)
                if not isinstance(typ, ArrType) or self._contract.properties(name):
                    return None
                parts.append((
                    name,
                    value.__array_interface__["data"][0],
                    value.shape,
                    value.strides,
                    value.dtype.str,
                    value.flags.writeable,
                ))
                owners.append(value)
            elif isinstance(value, int | float | np.number) and not isinstance(
                value, bool | np.bool_
            ):
                parts.append((name, type(value), value))
            else:
                return None
        return tuple(parts), tuple(owners)

    def prepare(self, **arguments: Any) -> Prepared:
        """Check this call once and reuse it on the same host arrays."""
        if self._context is not None:
            raise ValueError(
                f"{self._display()} runs on a device; prepare() is for a host "
                "build. A device call enqueues on its queue already"
            )
        from loopty.backends.executor import _quiet_parameter_finder
        from loopty.ir.contract import check_arguments, resolve_sizes
        from loopty.verify.isl_reading import declining
        from loopty.verify.refusal import naming_the_fix

        term, lowering = self._term, self._lowering
        supplied = self._supplied(arguments, None, [])
        strided_ranks, offset_dtypes, index_dtypes = self._require_layout(supplied)
        wide_indices = frozenset(
            name for name, dt in index_dtypes if dt == np.dtype(np.int64)
        )
        prepare_contract = (
            self._contract.for_call(wide_indices=wide_indices)
            if wide_indices
            else self._contract
        )
        check_arguments(
            dict(term.params),
            supplied,
            self._offsets_args,
            written=lowering.results,
            deferred_counts=term.deferred_counts,
            checks=prepare_contract,
        )
        sizes = resolve_sizes(dict(term.params), supplied)
        sized = self._sized_at(sizes, supplied, None)
        if sized["refusal"] is _NEEDS_VALUES:
            raise ValueError(
                f"{self._display()}: at these sizes a call's safety rests on its "
                "argument values, which a prepared call would not check again: "
                "make an ordinary call"
            )
        call, flags = self._call(supplied, sized, None, [])
        base_executor = sized.get("executor") or self._executor
        base_kernel = sized.get("kernel") or self._kernel
        heap_key = frozenset(sized.get("heap", ()))
        executor = self._variant_executor(
            strided_ranks,
            offset_dtypes,
            index_dtypes,
            base_executor,
            base_kernel,
            heap_key=heap_key,
        )
        prepared = Prepared(
            self._display(),
            executor,
            call,
            flags,
            dict(lowering.checks),
            tuple(sized.get("heap", {})),
            {name: supplied[name] for name in lowering.results},
            (declining, naming_the_fix, lowering, _quiet_parameter_finder),
        )
        prepared()
        prepared._bound = _bind_host(executor, call)
        prepared._layout_only = self._layout_key(supplied) is not None
        return prepared

    def _supplied(
        self, arguments: Mapping[str, Any], queue: Any, launch_wait: list[Any]
    ) -> dict[str, Any]:
        """The arguments by parameter, with a rule's result made; refuse a stray one."""
        plan = self._plan
        unknown = [name for name in arguments if name not in plan.names]
        if unknown:
            raise TypeError(
                f"{self._term.name} has no parameter {unknown[0]}; its parameters "
                f"are {', '.join(plan.names)}"
            )
        supplied = dict(arguments)
        result = self._term.result
        if result is not None and result not in supplied:
            dtype = plan.dtypes.get(result, np.dtype(np.float64))
            if self._context is not None:
                import pyopencl.array as cla

                buf = cla.zeros(queue, 1, dtype)
                launch_wait.extend(getattr(buf, "events", ()))
                supplied[result] = buf
            else:
                supplied[result] = np.zeros(1, dtype)
        missing = [
            name
            for name in plan.names
            if name not in supplied and not plan.set_aside(name)
        ]
        if missing:
            raise TypeError(
                f"{self._term.name} needs {', '.join(missing)}: a compiled call "
                "takes every argument of the kernel, by name"
            )
        return supplied

    def _is_count_free_ragged(self, name: str) -> bool:
        from loopty.ir.contract import counts_family
        from loopty.ir.term import ArrType

        typ = self._plan.types.get(name)
        if not isinstance(typ, ArrType) or not any(typ.ragged):
            return False
        family = counts_family(typ)
        return family is not None and family not in self._plan.types

    def _is_flexible_index_array(self, name: str, typ: Any) -> bool:
        """Whether ``name`` is a ``Fin[...]`` / ``Distinct[Fin[...]]`` index array..."""
        from loopty.ir.contract import _index_sort
        from loopty.ir.term import ArrType

        if not isinstance(typ, ArrType) or not _index_sort(typ.dtype):
            return False
        if name in getattr(self._term, "checked_arrays", ()):
            return False
        want = self._plan.dtypes.get(name)
        return want in _FLEX_INDEX_DTYPES

    def _require_layout(
        self, supplied: Mapping[str, Any]
    ) -> tuple[
        tuple[tuple[str, int], ...],
        tuple[tuple[str, np.dtype], ...],
        tuple[tuple[str, np.dtype], ...],
    ]:
        """Validate argument layouts and return strided, offset, and index overrides."""
        from loopty.ir.arr import Arr
        from loopty.ir.term import ArrType

        plan = self._plan
        device = self._context is not None
        strided: dict[str, int] = {}
        offset_overrides: dict[str, np.dtype] = {}
        index_overrides: dict[str, np.dtype] = {}
        for name, typ in plan.types.items():
            if name not in supplied or plan.set_aside(name):
                continue
            value = supplied[name]
            if not isinstance(typ, ArrType):
                if isinstance(value, Rows | Arr) or on_a_device(value) or (
                    isinstance(value, np.ndarray) and value.ndim
                ):
                    raise TypeError(
                        f"the argument {name} is an array, and {name} is a scalar "
                        f"parameter ({typ}): pass a number"
                    )
                continue
            if typ.domain is not None:
                idx_override = self._require_domain(name, typ, value)
                if idx_override is not None:
                    index_overrides[name] = idx_override
                continue
            if any(typ.ragged):
                if isinstance(value, Rows):
                    values, offsets = value.values, value.offsets
                elif isinstance(value, Arr) and value.is_ragged and not device:
                    values, offsets = value.numpy(), value.offsets
                else:
                    raise TypeError(
                        f"the argument {name} is ragged ({name}: {typ}), and a "
                        "compiled call takes a ragged argument as "
                        f"Rows(values, offsets=offsets){self._here()}"
                    )
                _is_strided, idx_override = self._require_array(
                    name, values, typ, allow_strided=False
                )
                if idx_override is not None:
                    index_overrides[name] = idx_override
                explicit = self._lowering.ragged.get(name)
                if explicit is not None and explicit not in supplied:
                    synthetic = explicit not in plan.types
                    want_off = plan.dtypes.get(explicit)
                    got_off = self._require_offsets(
                        name, offsets, want_off, synthetic=synthetic
                    )
                    if want_off is not None and got_off != want_off:
                        prev = offset_overrides.get(explicit)
                        if prev is not None and prev != got_off:
                            raise TypeError(
                                f"ragged arguments sharing {explicit} have mixed "
                                f"offset dtypes ({prev} and {got_off})"
                            )
                        offset_overrides[explicit] = got_off
                continue
            if isinstance(value, Rows):
                raise TypeError(
                    f"the argument {name} is a Rows, and {name}: {typ} has no "
                    "ragged axis: pass its array"
                )
            if isinstance(value, Arr) and not device:
                if value.is_ragged:
                    raise TypeError(
                        f"the argument {name} is a ragged Arr, and {name}: {typ} "
                        "has no ragged axis: pass its array"
                    )
                value = value.numpy()
            is_strided, idx_override = self._require_array(
                name, value, typ, allow_strided=device
            )
            if is_strided:
                strided[name] = len(typ.axes)
            if idx_override is not None:
                index_overrides[name] = idx_override
        return (
            tuple(sorted(strided.items())),
            tuple(sorted(offset_overrides.items())),
            tuple(sorted(index_overrides.items())),
        )

    def _here(self) -> str:
        if self._context is not None:
            return ", both arrays on the queue's device"
        return ", both numpy arrays"

    def _require_array(
        self, name: str, array: Any, typ: Any, *, allow_strided: bool = False
    ) -> tuple[bool, np.dtype | None]:
        """Validate ``array`` for ``name``; return ``(is_strided, index_override)``."""
        device = self._context is not None
        if device and not on_a_device(array):
            dev_name = (
                self._device.name.strip() if self._device is not None else "OpenCL"
            )
            raise TypeError(
                f"the argument {name} is {self._what(array)}, and this call runs on "
                f"{dev_name}: pass an array on the device, "
                f"pyopencl.array.to_device(queue, {name}), made once and kept"
            )
        if not device and not isinstance(array, np.ndarray):
            raise TypeError(
                f"the argument {name} is {self._what(array)}, and this call runs on "
                "the host: pass a numpy array, or compile a schedule for "
                "target='opencl' with compiled(queue)"
            )
        want = self._plan.dtypes.get(name)
        got = np.dtype(array.dtype)
        index_override: np.dtype | None = None
        if want is not None and got != want:
            if (
                self._is_flexible_index_array(name, typ)
                and got in _FLEX_INDEX_DTYPES
            ):
                index_override = got
            else:
                raise TypeError(self._dtype_refusal(name, got, want, typ))
        is_strided = not array.flags.c_contiguous
        if is_strided:
            if not allow_strided:
                raise TypeError(
                    f"the argument {name} is strided, not one contiguous block, and "
                    f"the kernel reads {name} as a contiguous array. A compiled call "
                    f"does not copy its arguments: pass a contiguous array (an output "
                    f"written into a copy would not reach {name})"
                )
            for axis, stride in enumerate(array.strides):
                if int(stride) % got.itemsize:
                    raise TypeError(
                        f"the argument {name} has stride {stride} bytes on axis "
                        f"{axis}, which is not aligned to its {got} element size "
                        f"({got.itemsize} bytes)"
                    )
        if device:
            self._require_device_offset(name, array, got)
            if array.context != self._context:
                raise TypeError(
                    f"the argument {name} is in another OpenCL context than the "
                    "queue this call was compiled for: make it with that queue"
                )
        return is_strided, index_override

    @staticmethod
    def _require_device_offset(label: str, array: Any, dtype: np.dtype) -> None:
        """Refuse an OpenCL array that starts inside a cell of its buffer."""
        offset = int(getattr(array, "offset", 0))
        if not offset:
            return
        if offset % dtype.itemsize:
            raise TypeError(
                f"the argument {label} starts {offset} bytes into its buffer, "
                f"which is not aligned to its {dtype} element size "
                f"({dtype.itemsize} bytes). A compiled call does not copy its "
                "arguments: pass an array aligned to its element size"
            )

    @staticmethod
    def _what(array: Any) -> str:
        from loopty.ir.arr import Arr

        if isinstance(array, Arr):
            return "an Arr, on the host"
        if isinstance(array, np.ndarray) or on_a_device(array):
            return _where(array)
        return f"a {type(array).__name__}"

    def _dtype_refusal(self, name: str, got: np.dtype, want: np.dtype, typ: Any) -> str:
        from loopty.ir.contract import _shown_sort, integral_sort

        sort = getattr(typ, "dtype", typ)
        why = ""
        if integral_sort(sort) and got.kind not in "iu":
            why = f": its elements are values of {sort}, which are whole numbers"
        fix = f"{name}.astype(np.{want.name})"
        if got.kind == "b" and want.itemsize == got.itemsize:
            fix = f"{name}.view(np.{want.name}), which copies nothing"
        return (
            f"the argument {name} holds {got}, and the kernel reads {name} as "
            f"{want}, the dtype it stores {_shown_sort(sort)} in{why}. A compiled "
            f"call does not convert its arguments, which would be a copy: pass "
            f"{fix}"
        )

    def _require_offsets(
        self,
        name: str,
        offsets: Any,
        want: np.dtype | None,
        *,
        synthetic: bool = False,
    ) -> np.dtype:
        got = np.dtype(offsets.dtype)
        flex = synthetic and (
            self._context is not None or self._is_count_free_ragged(name)
        )
        if want is not None and got != want:
            if not (flex and got in (np.dtype(np.int32), np.dtype(np.int64))):
                if self._context is None:
                    from loopty.ir.contract import stored_array

                    stored_array(f"{name}.offsets", offsets, want)
                raise TypeError(
                    f"the offsets of {name} are {got}, and the kernel reads where a "
                    f"row of {name} starts as {want}. A compiled call does not convert "
                    f"its arguments, which would be a copy: pass the offsets as "
                    f"{want}, offsets.astype(np.{want.name}), made once and kept"
                )
        if not offsets.flags.c_contiguous:
            raise TypeError(
                f"the offsets of {name} are strided, not one contiguous block; "
                "a compiled call does not copy its arguments: pass a contiguous "
                "array"
            )
        if self._context is not None:
            self._require_device_offset(f"offsets of {name}", offsets, got)
            if offsets.context != self._context:
                raise TypeError(
                    f"the offsets of {name} are in another OpenCL context than the "
                    "queue this call was compiled for: make them with that queue"
                )
        return got

    def _require_domain(
        self, name: str, typ: Any, value: Any
    ) -> np.dtype | None:
        from loopty.ir.arr import Arr

        if self._context is not None:
            raise TypeError(
                f"the argument {name} is an array over the domain {typ.domain}, "
                "which a compiled call on a device does not take yet: its cells "
                "are laid out by the domain on the host. Run the schedule with "
                "LoopyExecutor(queue=queue).run(...)"
            )
        if not (isinstance(value, Arr) and value.domain is not None):
            return None  # the contract names what an array over a domain needs
        _is_strided, idx_override = self._require_array(name, value.numpy(), typ)
        return idx_override


    def _sized_at(
        self, sizes: Mapping[str, int], supplied: Mapping[str, Any], queue: Any
    ) -> dict[str, Any]:
        """What a call at ``sizes`` needs beside its arrays, made once per size."""
        from loopty.ir.arr import Arr

        domains = frozenset(
            name
            for name, value in supplied.items()
            if isinstance(value, Arr) and value.domain is not None
        )
        aside = any(self._plan.set_aside(name) for name in supplied)
        key = (tuple(sorted(sizes.items())), domains, aside)
        with self._lock:
            kept = self._sized.get(key)
            if kept is not None:
                return kept
            made = self._make_sized(sizes, supplied, aside, queue)
            if len(self._sized) >= _SIZED_KEPT:
                # Made again at little cost: the build, the walk's typing and the
                # executors are kept apart from the sizes.
                self._sized.clear()
            self._sized[key] = made
            return made

    def _make_sized(
        self,
        sizes: Mapping[str, int],
        supplied: Mapping[str, Any],
        aside: bool,
        queue: Any,
    ) -> dict[str, Any]:
        from loopty.backends.executor import (
            _check_assumptions,
            _declared_layouts,
            _off_the_stack,
        )
        from loopty.ir.contract import made_extents, made_fibers
        from loopty.verify.isl_reading import declining
        from loopty.verify.refusal import NeedsHostValues, refuse_where_native_does

        term, lowering = self._term, self._lowering
        _check_assumptions(self._source, term, supplied)
        fibers: dict[str, list[Any]] = {}
        for fiber in term.fibers:
            fibers.setdefault(fiber.made, []).append(fiber)
        for name, typ in term.temporaries:
            made_fibers(fibers.get(name, ()), sizes)
            made_extents(((name, typ),), sizes)
        with declining():
            try:
                refused = refuse_where_native_does(
                    term, supplied, kernel=self._kernel, lowering=lowering,
                    values=False,
                )
            except NeedsHostValues as needs:
                refused = _NEEDS_VALUES
                replayed_for = str(needs.args[0]) if needs.args else term.name
                replayed_because = needs.args[1] if len(needs.args) > 1 else None
        if refused is not None and refused is not _NEEDS_VALUES:
            # A program's later call refused at these sizes: run() runs the
            # program up to it, and a compiled call refuses before it runs.
            raise refused
        layouts = _declared_layouts(term, lowering, supplied)
        fixed, values = self._plan.sized(layouts, sizes, aside)
        empty_launch = _all_domains_empty(term, sizes)
        made: dict[str, Any] = {
            "layouts": layouts,
            "values": values,
            "refusal": refused,
            "empty_launch": empty_launch,
        }
        if refused is _NEEDS_VALUES:
            made["replayed_for"] = replayed_for
            made["replayed_because"] = replayed_because
        if self._context is not None:
            import pyopencl.array as cla

            dev_fixed: dict[str, Any] = {}
            for name, value in fixed.items():
                if isinstance(value, np.ndarray):
                    dev_arr = cla.to_device(queue, value)
                    dev_fixed[name] = dev_arr
                else:
                    dev_fixed[name] = value
            made["fixed"] = dev_fixed
            return made
        made["fixed"] = fixed
        if term.temporaries:
            lengths = {
                arg: fixed[arg] for arg in lowering.temporary_sizes.values()
            }
            heap_kernel, heap = _off_the_stack(self._kernel, term, supplied, lengths)
            made["heap"] = heap
            made["kernel"] = heap_kernel
            made["executor"] = self._heap(frozenset(heap), (supplied, lengths))
        return made

    def _heap(
        self,
        moved: frozenset[str],
        at: tuple[Mapping[str, Any], Mapping[str, int]] | None,
    ) -> Any:
        """The executor of the kernel with the arrays ``moved`` on the heap, built..."""
        from loopty.backends.executor import _off_the_stack, _quiet_parameter_finder
        from loopty.backends.names import executor as safe_executor
        from loopty.verify.isl_reading import declining
        from loopty.verify.refusal import naming_the_fix

        with self._lock:
            executor = self._heaps.get(moved)
            if executor is None:
                supplied, lengths = at if at is not None else (None, None)
                kernel, _heap = _off_the_stack(
                    self._kernel, self._term, supplied, lengths
                )
                with (
                    declining(),
                    naming_the_fix(self._lowering),
                    _quiet_parameter_finder(),
                ):
                    executor = safe_executor(kernel)
                self._build(executor)
                self._heaps[moved] = executor
            return executor

    def _value_check_causes(
        self, sized: Mapping[str, Any], sizes: Mapping[str, int]
    ) -> list[str]:
        """Describe the accesses, spans, or conversions needing value checks."""
        from loopty.verify.refusal import (
            _listed,
            _said,
            resting_accesses,
            undecided_accesses,
            wrapping_conditions,
            wrapping_spans,
        )

        term = self._term
        stmt = sized.get("replayed_for", term.name)
        causes: list[str] = []
        wrapped = wrapping_conditions(term, sizes, of_sum=False)
        if wrapped:
            what = "; ".join(why for _stmt, why in wrapped[:2]) + (
                "; ..." if len(wrapped) > 2 else ""
            )
            causes.append(
                "a condition whose arithmetic may wrap natively at these "
                "sizes, where isl decides it by its exact count. The body runs "
                "each such statement over its loops with the condition "
                "computed as numpy computes it, and the call is refused where "
                f"numpy would run an instance the kernel leaves out. {what}"
            )
        if sized.get("replayed_because") != "condition" and any(
            s.id == stmt for s in term.stmts
        ):
            # The walk needed the values for a statement's own conversion or
            # store, before any access was asked.
            causes.append(
                f"a conversion or a store in {_said(term, stmt)} whose safety "
                "the argument values decide. State the bound that decides it "
                "(lanky check names it)"
            )
        else:
            wraps = wrapping_spans(term, sizes)
            if wraps:
                what = "; ".join(wraps[:2]) + ("; ..." if len(wraps) > 2 else "")
                causes.append(
                    "index arithmetic that may wrap: isl counts exactly, and an "
                    "in-bounds fact holds natively only where numpy computes the "
                    f"index exactly. {what}"
                )
            accesses = undecided_accesses(term, sizes)
            if accesses:
                what = "; ".join(accesses[:3]) + (
                    "; ..." if len(accesses) > 3 else ""
                )
                causes.append(
                    "an access whose in-bounds fact is not decided at these "
                    f"sizes: {what}. Index the axis with an array whose element "
                    "type is the axis's, or a shorter one (Arr[..., Fin[m]]), or "
                    "guard the access, and it is checked once, when the kernel "
                    "is built"
                )
            resting, written = resting_accesses(term)
            if resting:
                what = "; ".join(resting[:3]) + ("; ..." if len(resting) > 3 else "")
                fix = ""
                if written:
                    names = _listed(written)
                    it = "it" if len(written) == 1 else "them"
                    fix = (
                        f". The contract checks {names} when the call starts, "
                        f"and the body can change {it} before the access reads "
                        f"{it}. Compute {names} in another kernel and pass "
                        f"{it} in, and the access is checked once, when the "
                        "kernel is built"
                    )
                causes.append(
                    "an access that reads its index through what the kernel "
                    f"writes: {what}{fix}"
                )
            if not causes:
                causes.append(
                    f"what {term.name} reads at these sizes, which the walk "
                    "could not decide from the sizes alone"
                )
        return causes

    def _say_slow(self, sized: Mapping[str, Any], sizes: Mapping[str, int]) -> None:
        """Say once per compiled call that it replays the body (:class:`SlowCall`)."""
        if self._said_slow[0]:
            return
        self._said_slow[0] = True
        import warnings

        causes = self._value_check_causes(sized, sizes)
        why = ". It also checks ".join(causes)
        warnings.warn(
            SlowCall(
                f"{self._display()}: a call at these sizes runs the body in "
                f"Python on its arguments before the kernel, to check {why}"
            ),
            stacklevel=3,
        )

    def _refuse_on_values(
        self,
        supplied: Mapping[str, Any],
        *,
        sized: Mapping[str, Any] | None = None,
        sizes: Mapping[str, int] | None = None,
    ) -> None:
        """A call whose refusal question its values decide: the host's, or none."""
        from loopty.verify.isl_reading import declining
        from loopty.verify.refusal import refuse_where_native_does

        if self._context is not None:
            detail = ""
            if sized is not None and sizes is not None:
                causes = self._value_check_causes(sized, sizes)
                locs: list[str] = []
                for s in self._term.stmts:
                    if s.where and s.where not in locs:
                        locs.append(s.where)
                loc_str = f" (at {', '.join(locs[:3])})" if locs else ""
                if causes:
                    detail = f"\nOffending checks{loc_str}: " + "; ".join(causes)
            raise ValueError(
                f"{self._term.name} has an access or a conversion whose safety "
                "its argument values decide at these sizes, which the native "
                "run checks by running the body on them. A compiled call on a "
                "device does not copy its arguments to the host to do that: "
                "run it with LoopyExecutor(queue=queue).run(...) on numpy "
                "arrays, or state the bound that decides it (lanky check "
                f"names the access){detail}"
            )
        host = {
            name: value.numpy() if isinstance(value, Rows) else value
            for name, value in supplied.items()
        }
        with declining():
            refused = refuse_where_native_does(
                self._term, host, kernel=self._kernel, lowering=self._lowering
            )
        if refused is not None:
            raise refused


    def _call(
        self,
        supplied: Mapping[str, Any],
        sized: Mapping[str, Any],
        queue: Any,
        launch_wait: list[Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """The kernel's arguments for one call, and the flags of its checked points."""
        from loopty.backends.executor import _as_scalar
        from loopty.ir.arr import Arr
        from loopty.ir.term import ArrType

        plan, lowering = self._plan, self._lowering
        device = self._context is not None
        call: dict[str, Any] = {}
        for name, value in supplied.items():
            if plan.set_aside(name):
                continue
            if isinstance(value, Rows):
                call[name] = value.values
                offsets = lowering.ragged.get(name)
                if offsets is not None and offsets not in supplied:
                    call[offsets] = value.offsets
            elif isinstance(value, Arr):
                buffer = value.numpy()
                if value.domain is not None:
                    storage = lowering.storage.get(name, "box")
                    stored = value.stored(storage, sized["layouts"][name])
                    if stored is not buffer:
                        raise TypeError(
                            f"the argument {name} is laid out otherwise than the "
                            f"kernel reads it ({storage} over the declared "
                            "domain): a compiled call does not convert it. Build "
                            f"{name} with Arr.zeros(domain, storage={storage!r}) "
                            "over the kernel's own domain"
                        )
                    if name in plan.shapeless and isinstance(storage, str):
                        buffer = buffer.reshape(-1)
                elif value.is_ragged:
                    offsets = lowering.ragged.get(name)
                    if offsets is not None and offsets not in supplied:
                        call[offsets] = value.offsets
                call[name] = buffer
            elif on_a_device(value) or (
                isinstance(value, np.ndarray)
                and (value.ndim or isinstance(plan.types.get(name), ArrType))
            ):
                call[name] = value
            else:
                call[name] = _as_scalar(value, plan.dtypes.get(name))
        for fname, fval in sized["fixed"].items():
            if device and on_a_device(fval):
                launch_wait.extend(getattr(fval, "events", ()))
            call[fname] = fval
        for name, owner in self._term.stored_counts:
            if name in plan.declared:
                lengths = self._row_lengths(name, owner, supplied, queue, launch_wait)
                if device and on_a_device(lengths):
                    launch_wait.extend(getattr(lengths, "events", ()))
                call[name] = lengths
        flags: dict[str, Any] = {}
        for flag in lowering.checks:
            dtype = plan.dtypes.get(flag, np.dtype(np.int32))
            if device:
                import pyopencl.array as cla

                buf = cla.zeros(queue, 1, dtype)
                launch_wait.extend(getattr(buf, "events", ()))
                flags[flag] = buf
            else:
                flags[flag] = np.zeros(1, dtype)
            call[flag] = flags[flag]
        for name, value in sized["values"].items():
            call.setdefault(name, value)
        for name, (shape, dtype) in sized.get("heap", {}).items():
            call[name] = np.zeros(shape, dtype=dtype)
        for name in plan.shapeless:
            value = call.get(name)
            if value is not None and getattr(value, "size", 1) == 0:
                # An empty flat buffer is given one inert cell, which no index
                pad = self._pad(np.dtype(value.dtype), queue)
                if device and on_a_device(pad):
                    launch_wait.extend(getattr(pad, "events", ()))
                call[name] = pad
        return call, flags

    def _pad(self, dtype: np.dtype, queue: Any = None) -> Any:
        with self._lock:
            pad = self._pads.get(dtype)
            if pad is None:
                if self._context is not None:
                    import pyopencl.array as cla

                    pad = cla.zeros(queue, 1, dtype)
                else:
                    pad = np.zeros(1, dtype)
                self._pads[dtype] = pad
            return pad

    def _row_lengths(
        self,
        name: str,
        owner: str,
        supplied: Mapping[str, Any],
        queue: Any,
        launch_wait: list[Any],
    ) -> Any:
        """The physical row lengths of the ragged ``owner``, for a program's check."""
        from loopty.backends.device_contract import row_lengths
        from loopty.ir.arr import Arr

        value = supplied[owner]
        dtype = self._plan.dtypes.get(name, np.dtype(np.int64))
        if isinstance(value, Rows) and value.on_device:
            return row_lengths(queue, value, dtype, wait_for=launch_wait or None)
        if isinstance(value, Rows):
            return np.diff(value.offsets).astype(dtype)
        if isinstance(value, Arr) and value.is_ragged:
            return value.counts.astype(dtype)
        raise ValueError(f"the ragged argument {owner} needs its physical row offsets")


class PolymorphicCompiled:
    """Auto-dispatching compiled callable for generic ``DType`` / ``Const`` schedu..."""

    def __init__(
        self,
        schedule: Any,
        ctx_or_queue: Any = None,
        *,
        _once: tuple[str, ...] = (),
        _once_all: bool = False,
        _static_inputs: tuple[str, ...] = (),
        _auto_once: bool = False,
        _waivers: Mapping[str, str] | None = None,
    ) -> None:
        from loopty.verify.decided import held_waivers

        # A specialization is built when it is first called.
        sched_waivers = getattr(schedule, "_waivers", None) or {}
        self._waivers = (
            {**held_waivers(), **sched_waivers} if _waivers is None else _waivers
        )
        self._schedule = schedule
        self._source = schedule._source
        self._target = schedule.target
        self._ctx_or_queue = ctx_or_queue
        self._once = tuple(_once)
        self._once_all = bool(_once_all)
        self._static_inputs = tuple(_static_inputs)
        self._auto_once = bool(_auto_once)
        self._pos_names = _positional_names(schedule._source)
        self._cache: OrderedDict[tuple[Any, ...], Compiled] = OrderedDict()
        self._cache_max: int = 256
        self._lock = threading.RLock()
        self._tls = threading.local()
        if self._target == "opencl":
            if ctx_or_queue is None:
                raise TypeError(
                    f"{schedule!r} runs on an OpenCL device, and a compiled "
                    "call needs a context or queue: compiled(queue) or "
                    "compiled(context), with a pyopencl.CommandQueue or "
                    "pyopencl.Context"
                )
            bound_queue, context, device = _resolve_opencl_binding(ctx_or_queue)
            self._queue = bound_queue
            self._context = context
            self._device = device
        else:
            if ctx_or_queue is not None:
                raise TypeError(
                    f"{schedule!r} is a C schedule and runs on the host, "
                    "where no queue is needed: compiled(). Retarget it to run on "
                    "the queue's device: schedule.retarget('opencl').compiled(queue)"
                )
            self._queue = None
            self._context = None
            self._device = None

    @property
    def last_event(self) -> Any:
        """The OpenCL event of the calling thread's last launch (``None`` on C)."""
        return getattr(self._tls, "last_event", None)

    @last_event.setter
    def last_event(self, value: Any) -> None:
        self._tls.last_event = value

    @property
    def queue(self) -> Any:
        return self._queue

    @property
    def context(self) -> Any:
        return self._context

    @property
    def target(self) -> str:
        return self._target

    def _representative_compiled(self) -> Compiled | AdaptiveCompiled | None:
        """Return a representative concrete compiled variant if available."""
        import inspect

        with self._lock:
            if self._cache:
                return next(reversed(self._cache.values()))
        type_bindings: dict[Any, Any] = {}
        for dt in self._source.unbound_type_params:
            if dt.default is None:
                return None
            type_bindings[dt] = dt.default
        const_vals: dict[str, Any] = {}
        for cname, (_spec, default) in self._source.unbound_const_params.items():
            if default is inspect.Parameter.empty:
                return None
            const_vals[cname] = default
        return self._get_compiled(type_bindings, const_vals)

    def _require_representative(self, attr: str) -> Compiled | AdaptiveCompiled:
        rep = self._representative_compiled()
        if rep is None:
            raise TypeError(
                f"{self!r} has unbound DType/Const parameters with no default; "
                f"call .specialize(...) or run it once before accessing {attr}"
            )
        return rep

    @property
    def dtypes(self) -> dict[str, np.dtype]:
        """Array parameter dtypes of the active/default specialization."""
        return self._require_representative(".dtypes").dtypes

    @property
    def offsets_dtypes(self) -> dict[str, np.dtype]:
        """Ragged offsets dtypes of the active/default specialization."""
        return self._require_representative(".offsets_dtypes").offsets_dtypes

    @property
    def basis(self) -> Any:
        """What the active/default specialization rests on that is not proved."""
        return self._require_representative(".basis").basis

    @property
    def contract(self) -> tuple[str, ...]:
        """Argument contract lines of the active/default specialization."""
        return self._require_representative(".contract").contract

    def facts(self) -> list[Any]:
        """Argument contract ledger facts of the active/default specialization."""
        return self._require_representative(".facts()").facts()

    def __repr__(self) -> str:
        if self._device is not None:
            where = f"on {self._device.name.strip()}"
        elif self._context is not None:
            where = "on OpenCL"
        else:
            where = "on the host"
        if self._once_all:
            checking = ", checking all once per buffer"
        else:
            once = sorted(self._once)
            checking = f", checking {', '.join(once)} once per buffer" if once else ""
        return f"<compiled {self._schedule!r} {where}{checking}>"

    @property
    def static_inputs(self) -> frozenset[str]:
        """Static / checking-once input names configured on this callable."""
        return frozenset(self._static_inputs) | frozenset(self._once)

    def checking_once(self, *names: str) -> PolymorphicCompiled:
        """Return a copy forwarding ``checking_once(*names)`` to specializations."""
        if not names:
            return PolymorphicCompiled(
                self._schedule,
                self._ctx_or_queue,
                _once=self._once,
                _once_all=True,
                _static_inputs=self._static_inputs,
                _auto_once=self._auto_once,
                _waivers=self._waivers,
            )
        merged = tuple(dict.fromkeys((*self._once, *names)))
        return PolymorphicCompiled(
            self._schedule,
            self._ctx_or_queue,
            _once=merged,
            _once_all=self._once_all,
            _static_inputs=self._static_inputs,
            _auto_once=self._auto_once,
            _waivers=self._waivers,
        )

    def with_static_inputs(self, *names: str) -> PolymorphicCompiled:
        """Return a copy forwarding ``static_inputs`` to specializations."""
        import inspect

        valid = set(inspect.signature(self._source.fn).parameters)
        unknown = [n for n in names if n not in valid]
        if unknown:
            raise ValueError(
                f"{unknown[0]!r} is not a parameter of {self._source.qualname}"
            )
        merged = tuple(dict.fromkeys((*self._static_inputs, *names)))
        return PolymorphicCompiled(
            self._schedule,
            self._ctx_or_queue,
            _once=self._once,
            _once_all=self._once_all,
            _static_inputs=merged,
            _auto_once=self._auto_once,
            _waivers=self._waivers,
        )

    def auto_checking_once(self) -> PolymorphicCompiled:
        """Return a copy auto-memoizing read-only checked inputs per buffer."""
        return PolymorphicCompiled(
            self._schedule,
            self._ctx_or_queue,
            _once=self._once,
            _once_all=self._once_all,
            _static_inputs=self._static_inputs,
            _auto_once=True,
            _waivers=self._waivers,
        )

    def _apply_policies(self, compiled: Any) -> Any:
        if self._once_all:
            compiled = compiled.checking_once()
        elif self._once:
            compiled = compiled.checking_once(*self._once)
        if self._auto_once:
            compiled = compiled.auto_checking_once()
        elif self._static_inputs:
            compiled = compiled.with_static_inputs(*self._static_inputs)
        return compiled

    def specialize(
        self, mapping: Mapping[Any, Any] | None = None, /, **bindings: Any
    ) -> Compiled | PolymorphicCompiled:
        """Bind some or all ``DType`` / ``Const`` parameters and compile."""
        from loopty.verify.decided import under_waivers

        spec_sched = self._schedule.specialize(mapping, **bindings)
        with under_waivers(self._waivers):
            return self._apply_policies(spec_sched.compiled(self._ctx_or_queue))

    def _get_compiled(
        self, type_bindings: Mapping[Any, Any], const_values: Mapping[str, Any]
    ) -> Compiled:
        from loopty.verify.decided import under_waivers

        key = (
            tuple(sorted((dt.name, val) for dt, val in type_bindings.items())),
            tuple(sorted(const_values.items())),
        )
        with self._lock:
            found = self._cache.get(key)
            if found is not None:
                self._cache.move_to_end(key)
                return found
            spec_sched = self._schedule.specialize(type_bindings, **const_values)
            with under_waivers(self._waivers):
                compiled = self._apply_policies(
                    spec_sched.compiled(self._ctx_or_queue)
                )
            self._cache[key] = compiled
            self._cache.move_to_end(key)
            while len(self._cache) > self._cache_max:
                self._cache.popitem(last=False)
            return compiled

    def _prepare_dispatch(
        self,
        queue: Any,
        wait_for: Any,
        arguments: Mapping[str, Any],
    ) -> tuple[Compiled, dict[str, Any], list[Any]]:
        import inspect

        from loopty.ir.specialize import infer_type_bindings

        source = self._source
        unbound_consts = source.unbound_const_params
        unbound_types = source.unbound_type_params

        call_args = dict(arguments)
        const_vals: dict[str, Any] = {}
        for cname, (spec, default) in unbound_consts.items():
            if cname in call_args:
                const_vals[cname] = spec.check(call_args.pop(cname), cname)
            elif default is not inspect.Parameter.empty:
                const_vals[cname] = default
            else:
                raise TypeError(
                    f"{source.qualname} requires Const argument {cname}"
                )

        param_dtypes = source._param_dtypes
        type_bindings = infer_type_bindings(unbound_types, param_dtypes, call_args)
        spec_compiled = self._get_compiled(type_bindings, const_vals)

        # Promote read-only integer array inputs when bound DType is floating/complex.
        # NEVER silently copy a written output array.
        launch_wait: list[Any] = _normalize_wait_for(wait_for)
        written = set(spec_compiled._lowering.results)
        q = None
        for pname, dt in param_dtypes.items():
            if pname in written or pname not in call_args or dt not in type_bindings:
                continue
            want = spec_compiled._plan.dtypes.get(pname)
            if want is None or want.kind not in ("f", "c"):
                continue
            val = call_args[pname]
            if isinstance(val, Rows):
                if np.dtype(val.values.dtype).kind in ("i", "u"):
                    if val.on_device:
                        if q is None:
                            q = spec_compiled._resolve_call_queue(queue, call_args)
                        promoted = val.values.astype(want, queue=q)
                        launch_wait.extend(getattr(promoted, "events", ()))
                        call_args[pname] = Rows(promoted, offsets=val.offsets)
                    else:
                        call_args[pname] = Rows(
                            np.asarray(val.values, dtype=want), offsets=val.offsets
                        )
            elif on_a_device(val):
                if np.dtype(val.dtype).kind in ("i", "u"):
                    if q is None:
                        q = spec_compiled._resolve_call_queue(queue, call_args)
                    promoted = val.astype(want, queue=q)
                    launch_wait.extend(getattr(promoted, "events", ()))
                    call_args[pname] = promoted
            elif isinstance(val, np.ndarray):
                if val.dtype.kind in ("i", "u"):
                    call_args[pname] = np.asarray(val, dtype=want)

        return spec_compiled, call_args, launch_wait

    @property
    def __signature__(self) -> Any:
        """Signature matching the underlying generic ``@kernel`` parameters."""
        return _build_compiled_signature(
            _positional_names(self._source),
            self._source,
            is_opencl=self._target == "opencl",
        )

    def __call__(
        self, /, *args: Any, queue: Any = None, wait_for: Any = None, **arguments: Any
    ) -> dict[str, Any]:
        if self._target != "opencl":
            names = _positional_names(self._source)
            if queue is not None and "queue" in names:
                if "queue" in arguments:
                    raise TypeError(
                        f"{self._source.qualname} got multiple values for "
                        "argument 'queue'"
                    )
                arguments["queue"] = queue
                queue = None
            if args:
                arguments = _bind_positional_args(
                    names, args, arguments, self._source.qualname
                )
        else:
            if len(args) > 2:
                raise TypeError(
                    f"{self._source.qualname} on OpenCL takes at most 2 positional "
                    f"arguments (queue, wait_for), got {len(args)}"
                )
            if len(args) >= 1:
                if queue is not None:
                    raise TypeError(
                        f"{self._source.qualname} got multiple values for "
                        "argument 'queue'"
                    )
                queue = args[0]
            if len(args) >= 2:
                if wait_for is not None:
                    raise TypeError(
                        f"{self._source.qualname} got multiple values for "
                        "argument 'wait_for'"
                    )
                wait_for = args[1]
        spec_compiled, call_args, launch_wait = self._prepare_dispatch(
            queue, wait_for, arguments
        )
        out = spec_compiled(
            queue=queue, wait_for=_dedup_events(launch_wait), **call_args
        )
        self.last_event = spec_compiled.last_event
        return out

    def launch(
        self,
        queue: Any,
        *args: Any,
        wait_for: Any = None,
        checking_once: Any = (),
        auto_events: bool = True,
        **kwargs: Any,
    ) -> Any:
        """Dispatch to the matching specialization and return its ``cl.Event``."""
        once_key = _normalize_checking_once(checking_once)
        if once_key != ():
            with self._lock:
                by_once = self.__dict__.get("_launch_once_cache")
                if by_once is None:
                    by_once = {}
                    self._launch_once_cache = by_once
                target = by_once.get(once_key)
                if target is None:
                    target = (
                        self.checking_once()
                        if once_key is True
                        else self.checking_once(*once_key)
                    )
                    by_once[once_key] = target
            event = target.launch(
                queue, *args, wait_for=wait_for, auto_events=auto_events, **kwargs
            )
            self.last_event = target.last_event
            return event
        arguments = _bind_positional_args(
            self._pos_names, args, kwargs, self._source.qualname
        )
        spec_compiled, call_args, launch_wait = self._prepare_dispatch(
            queue, wait_for, arguments
        )
        event = spec_compiled.launch(
            queue,
            wait_for=_dedup_events(launch_wait),
            auto_events=auto_events,
            **call_args,
        )
        self.last_event = event
        return event


def _all_domains_empty(term: Any, sizes: Mapping[str, int]) -> bool:
    """Return True when every statement's compiled domain is empty at ``sizes``."""
    import islpy as isl

    from loopty.backends.lower import guarded_on_its_loops
    from loopty.ir.term import ArrType

    if not term.stmts:
        return True
    scalars = [name for name, typ in term.params if not isinstance(typ, ArrType)]
    for stmt in term.stmts:
        dom = (
            stmt.loop_domain
            if stmt.loop_domain is not None and guarded_on_its_loops(stmt, scalars)
            else stmt.domain
        )
        ctx = dom.get_ctx()
        nparam = dom.dim(isl.dim_type.param)
        for p_idx in range(nparam):
            pname = dom.get_dim_name(isl.dim_type.param, p_idx)
            if pname in sizes:
                dom = dom.fix_val(
                    isl.dim_type.param,
                    p_idx,
                    isl.Val.read_from_str(ctx, str(int(sizes[pname]))),
                )
        if not dom.is_empty():
            return False
    return True


def _extract_loop_extent(
    domains_for_loop: Sequence[tuple[Any, int]],
    sizes: Mapping[str, int],
) -> int | None:
    """Compute the concrete integer extent of a loop given runtime ``sizes``."""
    import islpy as isl

    if not domains_for_loop:
        return None
    best: int | None = None
    for domain, dim_idx in domains_for_loop:
        dom = domain
        ctx = dom.get_ctx()
        nparam = dom.dim(isl.dim_type.param)
        for p_idx in range(nparam):
            pname = dom.get_dim_name(isl.dim_type.param, p_idx)
            if pname in sizes:
                dom = dom.fix_val(
                    isl.dim_type.param,
                    p_idx,
                    isl.Val.int_from_si(ctx, int(sizes[pname])),
                )
        if dom.is_empty():
            extent = 0
        else:
            lo = dom.dim_min_val(dim_idx)
            hi = dom.dim_max_val(dim_idx)
            if not (lo.is_int() and hi.is_int()):
                return None
            extent = int(hi.to_python()) - int(lo.to_python()) + 1
        if best is None or extent > best:
            best = extent
    return best


class AdaptiveCompiled:
    """Adaptive OpenCL compiled callable for multi-axis / auto ``parallel_for``."""

    def __init__(
        self,
        schedule: Any,
        ctx_or_queue: Any = None,
        *,
        _once: tuple[str, ...] = (),
        _once_all: bool = False,
    ) -> None:
        from loopty.backends.device_contract import CallContract
        from loopty.backends.executor import ArgumentPlan, _entry_offsets
        from loopty.schedule import _resolve_device_object
        from loopty.verify.decided import check_basis, held_waivers

        plan = getattr(schedule, "_workgroup_plan", None)
        if plan is None:
            raise TypeError(
                f"{schedule!r} does not carry an adaptive work-group plan"
            )
        if schedule.target != "opencl":
            raise TypeError(
                f"{schedule!r} is a {schedule.target!r} schedule; "
                "AdaptiveCompiled requires target='opencl'"
            )
        schedule.require_buildable()
        #: What the build rests on that is not proved, and what was waived.
        self.basis = check_basis(schedule, checked_by_calls=True)
        self._waivers = {
            **held_waivers(),
            **(getattr(schedule, "_waivers", None) or {}),
        }
        if ctx_or_queue is None:
            raise TypeError(
                f"{schedule!r} runs on an OpenCL device, and a compiled "
                "call needs a context or queue: compiled(queue) or "
                "compiled(context), with a pyopencl.CommandQueue or "
                "pyopencl.Context"
            )
        bound_queue, context, device = _resolve_opencl_binding(ctx_or_queue)

        base = plan.base
        term = base._term
        lowering = base._lowering
        names = [name for name, _ in term.params]
        if "wait_for" in names:
            raise TypeError(
                f"{term.name} has a parameter called wait_for, which a compiled "
                "call keeps for the events it waits for. Rename the parameter"
            )
        if "queue" in names:
            raise TypeError(
                f"{term.name} has a parameter called queue, which a compiled "
                "OpenCL call keeps for the command queue. Rename the parameter"
            )

        self._schedule = schedule
        self._workgroup_plan = plan
        self._base = base
        self._loops = plan.loops
        self._prefer_inner = bool(plan.prefer_inner)
        self._fallback = plan.fallback
        self._plan_device = _resolve_device_object(plan.device)
        self._target_wg = plan.target_wg
        self._source = schedule._source
        self._term = term
        self._lowering = lowering
        self._target = schedule.target
        self._plan = ArgumentPlan(term, lowering)
        self._offsets_args = _entry_offsets(term, lowering)
        self._ctx_or_queue = ctx_or_queue
        self._queue = bound_queue
        self._context = context
        self._device = device
        self._once = tuple(_once)
        self._once_all = bool(_once_all)
        self._static_inputs: frozenset[str] = frozenset()
        self._lock = threading.RLock()
        self._variants: dict[tuple[int, int], Compiled] = {}
        self._once_variants: dict[
            tuple[tuple[int, int], tuple[str, ...], bool], Compiled
        ] = {}
        self._fallback_map: dict[tuple[int, int], tuple[int, int]] = {}
        self._extent_cache: dict[
            tuple[tuple[str, int], ...], tuple[int | None, int | None]
        ] = {}
        self._tls = threading.local()

        # Pre-collect statement domains and size parameters for fast extent queries.
        import islpy as isl

        loop_inames = tuple(
            base._loop(h, "parallel_for") for h in self._loops
        )
        self._loop_domains: tuple[tuple[tuple[Any, int], ...], ...] = tuple(
            tuple(
                (base._domains[sid], coords.index(iname))
                for sid, coords in base._layout.coords.items()
                if iname in coords and sid in base._domains
            )
            for iname in loop_inames
        )
        extent_params: set[str] = set()
        for group in self._loop_domains:
            for dom, _dim in group:
                extent_params.update(dom.get_var_names(isl.dim_type.param))
        self._extent_params: tuple[str, ...] = tuple(sorted(extent_params))

        contract = CallContract(dict(self._term.params), self._queue)
        if self._once_all:
            known = [
                n for n in self._plan.names if contract.properties(n)
            ]
            contract = contract.checking_once(known)
        elif self._once:
            contract = contract.checking_once(self._once)
        self._contract = contract

    def _copy(self, **changes: Any) -> AdaptiveCompiled:
        """Shallow copy sharing compiled tile & fallback caches."""
        other = object.__new__(AdaptiveCompiled)
        other.__dict__.update(self.__dict__)
        other.__dict__.update(changes)
        other._tls = threading.local()
        return other

    @property
    def last_event(self) -> Any:
        """The OpenCL event of the calling thread's last launch."""
        return getattr(self._tls, "last_event", None)

    @last_event.setter
    def last_event(self, value: Any) -> None:
        self._tls.last_event = value

    @property
    def queue(self) -> Any:
        return self._queue

    @property
    def context(self) -> Any:
        return self._context

    @property
    def target(self) -> str:
        return self._target

    @property
    def dtypes(self) -> dict[str, np.dtype]:
        from loopty.ir.term import ArrType

        return {
            name: self._plan.dtypes[name]
            for name, typ in self._plan.types.items()
            if isinstance(typ, ArrType) and name in self._plan.dtypes
        }

    @property
    def offsets_dtypes(self) -> dict[str, np.dtype]:
        return {
            name: self._plan.dtypes[offsets]
            for name, offsets in self._lowering.ragged.items()
            if name in self._plan.types and offsets in self._plan.dtypes
        }

    @property
    def contract(self) -> tuple[str, ...]:
        return tuple(
            f"{fact.statement} ({fact.status.value})" for fact in self.facts()
        )

    def facts(self) -> list[Any]:
        from lanky.ledger import Fact, Status, fact_id

        from loopty.schedule import Schedule, definition_of

        rows = []
        for name in self._plan.names:
            properties = self._contract.properties(name)
            if not properties:
                continue
            once = name in self._contract.once
            how = (
                "checked on first use of this buffer, assumed unchanged since"
                if once
                else "checked on the device at every call"
            )
            if isinstance(self._schedule, Schedule):
                identifier = self._schedule.fact_id("argument", detail=name)
                at = self._schedule.where
            else:
                identifier = fact_id(
                    "argument",
                    **definition_of(self._source, self._term),
                    detail=name,
                )
                at = self._term.where
            rows.append(
                Fact(
                    id=identifier,
                    kind="argument",
                    statement=f"{name}: {', '.join(properties)}, {how}",
                    status=Status.ASSUMED if once else Status.TESTED,
                    decided_by=None if once else "contract",
                    provenance={"target": self._target, "once": once},
                    where=at,
                    owner=self._term.name,
                )
            )
        return rows

    @property
    def static_inputs(self) -> frozenset[str]:
        """Parameter names declared static / checked once per live buffer."""
        return self._static_inputs | self._contract.once

    def checking_once(self, *names: str) -> AdaptiveCompiled:
        """Return a copy checking ``names`` on first use of each buffer only."""
        known = [
            name for name in self._plan.names if self._contract.properties(name)
        ]
        if not names:
            return self._copy(
                _once=tuple(known),
                _once_all=True,
                _contract=self._contract.checking_once(known),
            )
        unknown = [name for name in names if name not in known]
        if unknown:
            raise ValueError(
                f"{unknown[0]} is not an argument of {self._term.name} whose values "
                "a call checks; those are "
                + (", ".join(known) if known else "none")
            )
        merged = tuple(dict.fromkeys((*self._once, *names)))
        return self._copy(
            _once=merged,
            _contract=self._contract.checking_once(merged),
        )

    def with_static_inputs(self, *names: str) -> AdaptiveCompiled:
        """Return a copy treating ``names`` as static (checked once per buffer)."""
        valid = set(self._plan.names)
        unknown = [n for n in names if n not in valid]
        if unknown:
            raise ValueError(
                f"{unknown[0]!r} is not a parameter of {self._term.name}; "
                f"parameters are {', '.join(self._plan.names)}"
            )
        written = set(self._lowering.results)
        bad_written = [
            n for n in names if n in written and self._contract.properties(n)
        ]
        if bad_written:
            raise ValueError(
                f"{bad_written[0]!r} is written by {self._term.name} and cannot "
                "be declared in static_inputs"
            )
        checked = tuple(
            dict.fromkeys(n for n in names if self._contract.properties(n))
        )
        merged_once = tuple(dict.fromkeys((*self._once, *checked)))
        new_contract = (
            self._contract.checking_once(merged_once)
            if merged_once
            else self._contract
        )
        return self._copy(
            _once=merged_once,
            _contract=new_contract,
            _static_inputs=self._static_inputs | frozenset(names),
        )

    def auto_checking_once(self) -> AdaptiveCompiled:
        """Automatically memoize value checks for all read-only checked inputs."""
        written = set(self._lowering.results)
        ro_checked = tuple(
            name
            for name in self._plan.names
            if name not in written and self._contract.properties(name)
        )
        if not ro_checked:
            return self
        merged_once = tuple(dict.fromkeys((*self._once, *ro_checked)))
        return self._copy(
            _once=merged_once,
            _contract=self._contract.checking_once(merged_once),
            _static_inputs=self._static_inputs | frozenset(ro_checked),
        )

    def __repr__(self) -> str:
        if self._device is not None:
            where = f"on {self._device.name.strip()}"
        else:
            where = "on OpenCL"
        once = sorted(self._contract.once)
        checking = f", checking {', '.join(once)} once per buffer" if once else ""
        return f"<adaptive compiled {self._schedule!r} {where}{checking}>"

    def _resolve_call_queue(self, queue: Any, supplied: Mapping[str, Any]) -> Any:
        """Resolve the OpenCL ``CommandQueue`` for a call and validate its context."""
        if queue is not None:
            if not hasattr(queue, "context"):
                raise TypeError(
                    "an OpenCL call expects a pyopencl.CommandQueue for queue=, "
                    f"got {type(queue).__name__}"
                )
            if queue.context != self._context:
                raise TypeError(
                    "the queue passed to this compiled call belongs to another "
                    "OpenCL context than the one it was compiled for"
                )
            return queue
        if self._queue is not None:
            return self._queue
        for value in supplied.values():
            arr = value.values if isinstance(value, Rows) else value
            if on_a_device(arr):
                q = getattr(arr, "queue", None)
                if q is not None:
                    if q.context != self._context:
                        raise TypeError(
                            "the device array's queue belongs to another OpenCL "
                            "context than the one this call was compiled for"
                        )
                    return q
        raise TypeError(
            f"{self._schedule!r} was compiled with an OpenCL Context and no "
            "default queue: pass queue=... or device arrays with an attached queue"
        )

    def _select_device(self, queue: Any) -> Any:
        if self._plan_device is not None:
            return self._plan_device
        if queue is not None and hasattr(queue, "device"):
            return queue.device
        return self._device

    def _extract_extents(
        self, arguments: Mapping[str, Any]
    ) -> tuple[int | None, int | None]:
        """Extract runtime ``(outer_extent, inner_extent)`` cached by size params."""
        from loopty.ir.contract import resolve_sizes

        try:
            sizes = resolve_sizes(dict(self._term.params), arguments)
        except Exception:  # noqa: BLE001
            # Let the variant's full validation raise the standard loopty error.
            return (None, 1 if len(self._loops) == 1 else None)

        key = tuple(
            (p, int(sizes[p])) for p in self._extent_params if p in sizes
        )
        with self._lock:
            cached = self._extent_cache.get(key)
            if cached is not None:
                return cached

        outer_ext = _extract_loop_extent(self._loop_domains[0], sizes)
        inner_ext = (
            1
            if len(self._loop_domains) == 1
            else _extract_loop_extent(self._loop_domains[1], sizes)
        )
        result = (outer_ext, inner_ext)
        with self._lock:
            if len(self._extent_cache) >= _SIZED_KEPT:
                self._extent_cache.clear()
            self._extent_cache[key] = result
        return result

    def _get_variant(self, tile: tuple[int, int]) -> Compiled:
        from loopty.verify.decided import under_waivers

        """Build or fetch the cached :class:`Compiled` variant for ``tile``."""
        from loopty.schedule import _apply_wg_tile

        once_key = (tile, self._once, self._once_all)
        with self._lock:
            found = self._once_variants.get(once_key)
            if found is not None:
                return found
            base_compiled = self._variants.get(tile)
            if base_compiled is None:
                sched = _apply_wg_tile(
                    self._base,
                    self._loops,
                    tile,
                    prefer_inner=self._prefer_inner,
                )
                binding = (
                    self._queue
                    if self._queue is not None
                    else _inner_context(self._context)
                )
                with under_waivers(self._waivers):
                    base_compiled = Compiled(sched, binding)
                self._variants[tile] = base_compiled
            if self._once_all:
                variant = base_compiled.checking_once()
            elif self._once:
                variant = base_compiled.checking_once(*self._once)
            else:
                variant = base_compiled
            self._once_variants[once_key] = variant
            return variant

    def _invoke_adaptive(
        self,
        queue: Any,
        wait_for: Any,
        arguments: Mapping[str, Any],
        *,
        auto_events: bool,
        return_outputs: bool,
    ) -> Any:
        q = self._resolve_call_queue(queue, arguments)
        dev = self._select_device(q)
        outer_ext, inner_ext = self._extract_extents(arguments)
        original_tile = _choose_wg_tile(
            dev,
            outer_ext,
            inner_ext,
            prefer_inner=self._prefer_inner,
            target_wg=self._target_wg,
            force_gpu=(self._workgroup_plan.device == "gpu"),
        )
        with self._lock:
            cur_tile = self._fallback_map.get(original_tile, original_tile)

        while True:
            variant = self._get_variant(cur_tile)
            try:
                out = variant._invoke(
                    q,
                    wait_for,
                    arguments,
                    skip_contract=False,
                    auto_events=auto_events,
                    return_outputs=return_outputs,
                    _trace_spec=f"tile={cur_tile}",
                )
            except Exception as exc:
                if self._fallback == "shrink" and _is_wg_launch_error(exc):
                    nxt = _shrink_tile(cur_tile, prefer_inner=self._prefer_inner)
                    if nxt is not None:
                        cur_tile = nxt
                        continue
                raise
            if cur_tile != original_tile:
                with self._lock:
                    self._fallback_map[original_tile] = cur_tile
            self.last_event = variant.last_event
            return out

    def __call__(
        self, /, queue: Any = None, wait_for: Any = None, **arguments: Any
    ) -> dict[str, Any]:
        return self._invoke_adaptive(
            queue,
            wait_for,
            arguments,
            auto_events=False,
            return_outputs=True,
        )

    def launch(
        self,
        queue: Any,
        *args: Any,
        wait_for: Any = None,
        checking_once: Any = (),
        auto_events: bool = True,
        **kwargs: Any,
    ) -> Any:
        """Select/compile the best tile, enqueue on ``queue``, return ``cl.Event``."""
        once_key = _normalize_checking_once(checking_once)
        if once_key != ():
            with self._lock:
                by_once = self.__dict__.get("_launch_once_cache")
                if by_once is None:
                    by_once = {}
                    self._launch_once_cache = by_once
                target = by_once.get(once_key)
                if target is None:
                    target = (
                        self.checking_once()
                        if once_key is True
                        else self.checking_once(*once_key)
                    )
                    by_once[once_key] = target
            event = target.launch(
                queue, *args, wait_for=wait_for, auto_events=auto_events, **kwargs
            )
            self.last_event = target.last_event
            return event
        arguments = _bind_positional_args(
            self._plan.names, args, kwargs, self._term.name
        )
        return self._invoke_adaptive(
            queue,
            wait_for,
            arguments,
            auto_events=auto_events,
            return_outputs=False,
        )


def _bind_host(executor, call):
    """Freeze one Loopy C invocation after the checked run."""
    from loopy.target.c import c_execution as host

    from loopty.backends.targets import HostExecutor

    try:
        if type(executor) is not HostExecutor or executor.packing_controller:
            return None
        info = executor.translation_unit_info(executor.arg_to_dtype(call))
        if len(info.c_kernels) != 1:
            return None
        kernel = info.c_kernels[0]
        if type(kernel) is not host.CompiledCKernel:
            return None
        fn = kernel._fn
        if fn.restype is not None or not fn.argtypes:
            return None
        launches = []
        info.invoker([lambda *args: launches.append(args)], **call)
        if len(launches) != 1:
            return None
        pointers, buffers = [], []
        original = {id(a) for a in call.values()}
        for arg, kind in zip(launches[0], fn.argtypes, strict=True):
            if type(arg) is np.ndarray:
                if id(arg) not in original or not arg.size:
                    return None
                pointers.append(arg.ctypes.data_as(kind))
                buffers.append((
                    arg, arg.ctypes.data, arg.shape, arg.strides, arg.dtype,
                    arg.flags.writeable, arg.flags.writeable and arg.flags.c_contiguous,
                ))
            elif type(arg) in (int, float, bool):
                pointers.append(kind(arg))
            else:
                return None
    except (AttributeError, TypeError, ValueError, NotImplementedError):
        return None

    return _Direct(fn, pointers, buffers, getattr(kernel, "code", ""))


class DirectBinding:
    """One checked ABI binding. Keep the library and array owners alive."""

    def __init__(self, fn, pointers, buffers, source):
        self.fn = fn
        self.pointers = pointers
        self.buffers = buffers
        self.source = source

    def __call__(self):
        check_buffers(self.buffers)
        self.fn(*self.pointers)


_Direct = DirectBinding


def check_buffers(buffers, borrow=c_char.from_buffer):
    # Borrow a single byte to query the current address of writable C arrays.
    for a, address, shape, strides, dtype, writable, direct in buffers:
        # Matching strides, shape and dtype imply unchanged contiguity.
        # Cache the address query choice, never the result of that query.
        if (
            a.shape != shape
            or a.strides != strides
            or a.dtype != dtype
            or a.flags.writeable != writable
        ):
            raise ValueError("prepared buffer changed layout, prepare again")
        current = addressof(borrow(a)) if direct else a.ctypes.data
        if current != address:
            raise ValueError("prepared buffer changed layout, prepare again")


_check_buffers = check_buffers


class Prepared:
    """A host call on fixed arrays, checked once: :meth:`Compiled.prepare`."""

    def __init__(
        self,
        name: str,
        executor: Any,
        call: dict[str, Any],
        flags: dict[str, Any],
        checks: dict[str, str],
        heap: tuple[str, ...],
        results: dict[str, Any],
        context: tuple[Any, ...],
    ) -> None:
        self._name = name
        self._executor = executor
        self._call = call
        self._flags = flags
        self._checks = checks
        self._heap = tuple(call[name] for name in heap)
        self.results = results
        self._context = context
        self._bound = None
        self._layout_only = False
        self._plain = not (heap or flags or checks)

    def __repr__(self) -> str:
        return f"<prepared {self._name} on the host>"

    @property
    def direct_binding(self) -> DirectBinding | None:
        """Direct layout-only host ABI binding, or ``None`` if unavailable."""
        if (
            self._plain
            and self._layout_only
            and isinstance(self._bound, DirectBinding)
        ):
            return self._bound
        return None

    def __call__(self) -> dict[str, Any]:
        """Run the kernel again on the prepared arrays; return the outputs."""
        # Plain direct kernels have neither heap to clear nor live program
        # checks. Keep the same buffer guards, skipping only empty passes.
        if self._plain and self._bound is not None:
            self._bound()
            return self.results
        declining, naming_the_fix, lowering, quiet = self._context
        for array in self._heap:
            array.fill(0)
        for flag in self._flags.values():
            flag.fill(0)
        if self._bound is None:
            with declining(), naming_the_fix(lowering), quiet():
                self._executor(**self._call)
        else:
            self._bound()
        for flag, message in self._checks.items():
            if np.asarray(self._flags[flag]).reshape(-1)[0]:
                raise ValueError(message)
        return self.results
