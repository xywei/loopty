"""OpenCL work-group tile selection, resplitting, and loopy kernel variant builders."""

from __future__ import annotations

import math
import sys
import threading
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np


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
