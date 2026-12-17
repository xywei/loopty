"""A compiled call: a schedule built once, then called on arrays where they are.

``schedule.compiled(queue)`` traces, checks and builds a device schedule once,
for the context of the caller's pyopencl queue, and returns a callable that
takes the kernel's arguments by name as device arrays, enqueues the kernel on
that queue and writes its outputs into the arrays passed::

    schedule = Schedule(p2p, target="opencl").on_groups(p2p.t)
    p2p_on_device = schedule.compiled(queue)
    p2p_on_device(
        cnt=cnt_d, x=x_d, y=y_d, q=q_d,
        lst=Rows(lst_d, offsets=offsets_d),             # a ragged argument
        contribution=Rows(contribution_d, offsets=offsets_d),
        pot=pot_d,                                       # written in place
    )

Nothing is copied to the host and nothing is converted. An array is passed as
the dtype the kernel reads it as, contiguous, and in the queue's context, or
the call is refused naming the argument and the dtype; :meth:`LoopyExecutor.run
<loopty.executor.LoopyExecutor.run>` is the call that converts and copies.
The argument contract every call owes the term is checked on the device
(:mod:`loopty.device_contract`): the same checks, the same messages, and only
counts read back. :meth:`Compiled.checking_once` checks named arguments once
per buffer, for arrays built once and used many times.

A call returns once the kernel is enqueued, as a pyopencl kernel does: read
an output on the host after waiting for :attr:`Compiled.last_event`, or
through a ``.get()``, which waits. It waits for the device itself only where
the contract's counts are read, before the launch, and where the kernel has a
checked point, whose flag of four bytes is read after it to raise the error
the native run raises.

``schedule.compiled()`` on a C schedule is the same call on the host: numpy
arrays in, used as they are, outputs written in place, the kernel built once,
and the argument contract checked on the host.

:class:`Rows` is a ragged argument of a compiled call: flat values and row
offsets, kept where they are. :class:`~loopty.arr.Arr` stays the host's
array; ``Rows.numpy()`` makes the host copy, when one is wanted.
"""

from __future__ import annotations

import sys
import threading
import weakref
from collections.abc import Iterable, Mapping
from ctypes import addressof, c_char
from dataclasses import dataclass, field
from typing import Any

import numpy as np

__all__ = [
    "Compiled",
    "PolymorphicCompiled",
    "Prepared",
    "Rows",
    "SlowCall",
    "compiled_only",
    "on_a_device",
]


class SlowCall(UserWarning):
    """A compiled call that runs the kernel's body in Python before the kernel.

    Issued once per compiled call, the first time it does so. Four causes
    make a call replay the body on its arguments, which can cost thousands of
    times the kernel: an access whose in-bounds fact is not decided at the
    call's sizes; index arithmetic computed in a numpy integer that may wrap
    at the call's sizes and scalars, so that the facts, which count exactly,
    may not hold natively; an access that reads its index from an array the
    kernel writes, whose element sort the contract checked only when the call
    started; and a conversion or a store whose safety the argument values
    decide. The message names the cause it found and how to have it decided
    instead.
    """


def on_a_device(value: Any) -> bool:
    """Whether ``value`` is a pyopencl array, without importing pyopencl."""
    module = sys.modules.get("pyopencl.array")
    return module is not None and isinstance(value, module.Array)


def _where(value: Any) -> str:
    """Where an array is, in words: a refusal names it."""
    return "an array on an OpenCL device" if on_a_device(value) else "a numpy array"


class Rows:
    """A ragged argument of a compiled call: flat values and where each row starts.

    ``Rows(values, offsets=offsets)`` is the ragged array whose row ``r`` is
    ``values[offsets[r]:offsets[r + 1]]``, as :meth:`loopty.arr.Arr.ragged`
    lays one out, with both arrays kept where they are: device arrays for a
    call on a device, numpy arrays for a C call. Building one reads no value;
    a compiled call checks the offsets where they are, and refuses offsets of
    another dtype than the kernel reads a row's start as. Several ragged
    arguments of one counts family may share one offsets array.

    :meth:`numpy` copies the rows to the host, as an :class:`~loopty.arr.Arr`:
    a copy made on purpose, and the only one.
    """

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
        """The rows on the host, as a ragged :class:`~loopty.arr.Arr`; a copy.

        From a device, both arrays are copied; numpy arrays are shared, with
        the offsets as 64-bit integers, the dtype an ``Arr`` keeps them in.
        """
        from loopty.arr import Arr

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
    """Refuse a device array or a :class:`Rows` where numpy arrays are taken.

    A native call, :meth:`~loopty.executor.LoopyExecutor.run` and the
    differential comparison take numpy arrays and :class:`~loopty.arr.Arr`;
    the call that takes arrays where they are is a compiled call.
    """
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
#: it starts again.
_SIZED_KEPT = 1024


_NEEDS_VALUES = _Missing()


def _with_auto_offsets(kernel: Any, lowering: Any) -> Any:
    """Give every OpenCL ``GlobalArg`` ``offset=lp.auto`` for zero-copy views.

    Compiled OpenCL calls accept contiguous ``pyopencl.array.Array`` slices
    starting at an element-aligned byte offset in their buffer without copying.
    Internal checked-point flags (always allocated fresh at offset 0 by
    :class:`Compiled`) keep ``offset=0``.
    """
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
            callables[name] = clbl.copy(subkernel=sub.copy(args=new_args))
            updated = True
    if not updated:
        return kernel
    return kernel.copy(callables_table=type(kernel.callables_table)(callables))


def _resolve_opencl_binding(ctx_or_queue: Any) -> tuple[Any, Any, Any]:
    """Resolve ``ctx_or_queue`` into ``(queue_or_None, context, device_or_None)``.

    Accepts either a ``pyopencl.CommandQueue`` or a ``pyopencl.Context`` without
    eagerly importing ``pyopencl``.
    """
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


def _with_variant(
    kernel: Any,
    strided_ranks: tuple[tuple[str, int], ...],
    offset_dtypes: tuple[tuple[str, np.dtype], ...],
) -> Any:
    """Build a loopy kernel variant for strided dense arrays and/or int64 offsets."""
    import loopy as lp

    strided_map = dict(strided_ranks)
    offset_map = dict(offset_dtypes)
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
                    arg.name in offset_map
                    and np.dtype(arg.dtype) != offset_map[arg.name]
                ):
                    arg = arg.copy(dtype=offset_map[arg.name])
                    changed = True
            new_args.append(arg)
        new_temp_vars = dict(sub.temporary_variables)
        if any(dt == np.dtype(np.int64) for dt in offset_map.values()):
            # Promote row-length count temporaries derived from int64 offsets if needed
            for tname, tvar in list(new_temp_vars.items()):
                if (
                    tvar.shape == ()
                    and tvar.dtype is not None
                    and getattr(tvar.dtype, "numpy_dtype", None) == np.dtype(np.int32)
                    and tname in {
                        insn.assignee_name
                        for insn in sub.instructions
                        if getattr(insn, "id", "").endswith("_init")
                        and any(
                            dep in offset_map for dep in insn.read_dependency_names()
                        )
                    }
                ):
                    new_temp_vars[tname] = tvar.copy(dtype=np.dtype(np.int64))
                    changed = True
        if changed:
            callables[cname] = clbl.copy(
                subkernel=sub.copy(args=new_args, temporary_variables=new_temp_vars)
            )
            updated = True
    if not updated:
        return kernel
    return kernel.copy(callables_table=type(kernel.callables_table)(callables))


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
    """Re-replay ``schedule`` with a split factor ``<= max_wg``, or ``on_groups``."""
    from loopty.schedule import Schedule, _replaying

    if not isinstance(schedule, Schedule):
        return None
    steps = list(schedule._steps)
    at = list(schedule._steps_at)
    # Find the last split whose inner child is tagged on items
    split_indices = [i for i, (m, _a, _kw) in enumerate(steps) if m == "split"]
    if not split_indices:
        return None
    new_wg = 1 << (max_wg.bit_length() - 1) if max_wg >= 1 else 1
    idx = split_indices[-1]
    _method, sargs, skwargs = steps[idx]
    if len(sargs) < 2 or not isinstance(sargs[1], int):
        return None
    loop_handle, old_factor = sargs[0], sargs[1]
    if old_factor <= 1:
        return None
    if new_wg >= 2 and new_wg < old_factor:
        new_steps = list(steps)
        new_steps[idx] = ("split", (loop_handle, new_wg, *sargs[2:]), skwargs)
        new_at = list(at)
    else:
        # Fall back to on_groups(loop) by dropping split & on_items(loop.inner)
        # and rewriting on_groups(loop.outer) -> on_groups(loop).
        new_steps = []
        new_at = []
        for i, ((m, a, kw), line) in enumerate(zip(steps, at, strict=True)):
            if i == idx:
                continue
            if m == "on_items" and a and a[0] == loop_handle.inner:
                continue
            if m == "on_groups" and a and a[0] == loop_handle.outer:
                new_steps.append(("on_groups", (loop_handle, *a[1:]), kw))
                new_at.append(line)
                continue
            if m == "tag" and a and isinstance(a[0], Mapping):
                cleaned = {}
                for k, v in a[0].items():
                    if k == loop_handle.inner:
                        continue
                    if k == loop_handle.outer:
                        cleaned[loop_handle] = v
                    else:
                        cleaned[k] = v
                if cleaned:
                    new_steps.append((m, (cleaned, *a[1:]), kw))
                    new_at.append(line)
                continue
            new_steps.append((m, a, kw))
            new_at.append(line)
    rebuilt = Schedule(
        schedule._source,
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
    variants: dict[
        tuple[frozenset[str], tuple[tuple[str, np.dtype], ...]], Any
    ] = field(default_factory=dict)
    pads: dict[np.dtype, Any] = field(default_factory=dict)
    fixed_device: dict[tuple[Any, ...], dict[str, Any]] = field(default_factory=dict)
    lock: threading.RLock = field(default_factory=threading.RLock)


def _inner_context(context: Any) -> Any:
    """Return a distinct Python wrapper to the same C ``cl_context``.

    Allows ``WeakKeyDictionary[cl.Context, ...]`` entries to hold OpenCL
    programs/executors without creating a strong reference back to the caller's
    ``Context`` wrapper object: when the caller drops ``context``, the weak
    entry evicts immediately and releases the retained C ``cl_context``.
    """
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
    from loopty import build_cache
    from loopty.schedule import Schedule

    dev_id = getattr(device, "int_ptr", id(device)) if device is not None else None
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


class Compiled:
    """A kernel built once, called on arrays where they are.

    Made by :meth:`loopty.schedule.Schedule.compiled`; see the module for
    what a call does. On OpenCL, accepts either a ``pyopencl.Context`` or a
    ``pyopencl.CommandQueue`` and shares its compiled build weakly per context.
    A call takes the kernel's arguments by name, optional ``queue=`` (defaulting
    to the bound queue or inferred from the first device array), and
    ``wait_for=``, the pyopencl events to wait for before the contract's
    checks and the kernel run; it returns the outputs, the arrays passed for
    them, by name. :attr:`last_event` is the event of the last launch
    (``None`` on the C target).
    """

    def __init__(self, obj: Any, queue: Any = None) -> None:
        from loopty.device_contract import CallContract
        from loopty.executor import ArgumentPlan, _entry_offsets, _resolve, for_device
        from loopty.isl_reading import declining
        from loopty.launches import LaunchPlan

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
        self._term = term
        self._lowering = lowering
        self._target = target
        self._plan = ArgumentPlan(term, lowering)
        self._offsets_args = _entry_offsets(term, lowering)
        #: What a call at a set of sizes needs beside its arrays, by the sizes
        #: (:meth:`_sized_at`); at most :data:`_SIZED_KEPT` of them.
        self._sized: dict[tuple[Any, ...], dict[str, Any]] = {}
        #: A C program's executor with its arrays on the heap, by the arrays
        #: moved there, which is the same code at every size (:meth:`_heap`).
        self._heaps: dict[frozenset[str], Any] = {}
        self._pads: dict[np.dtype, Any] = {}
        self._variants: dict[
            tuple[frozenset[str], tuple[tuple[str, np.dtype], ...]], Any
        ] = {}
        #: The key of the last host call whose checks read only their layout,
        #: with its sizes, as one tuple that a call reads and replaces whole,
        #: so that two threads never pair one call's key with another's
        #: sizes; see :meth:`_layout_key`.
        self._checked: tuple[tuple[Any, ...], Mapping[str, Any]] | None = None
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
            with _CONTEXT_CACHE_LOCK:
                bucket = _context_bucket(context) if cache_key is not None else None
                core = bucket.get(cache_key) if bucket is not None else None
                if core is None:
                    exec_ctx = _inner_context(context)
                    built_kernel = for_device(
                        _with_auto_offsets(kernel, lowering), lowering, device
                    )
                    built_executor = built_kernel.executor(exec_ctx)
                    info = self._build(built_executor)
                    # WORK_GROUP_SIZE safeguard: never crash with
                    # INVALID_WORK_GROUP_SIZE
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
                            cur_source = rebuilt
                            with declining():
                                term, kernel, lowering, _t = _resolve(cur_source)
                            built_kernel = for_device(
                                _with_auto_offsets(kernel, lowering), lowering, device
                            )
                            built_executor = built_kernel.executor(exec_ctx)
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
            if not term.temporaries:
                self._executor = kernel.executor()
                self._build(self._executor)
            else:
                # The arrays a call moves off the stack are all of them unless
                # one is empty at its sizes: that build is made now, once.
                from loopty.lower import movable_temporaries

                self._heap(frozenset(movable_temporaries(kernel, term)), None)
        self._contract = CallContract(dict(self._term.params), self._queue)
        self._find_probes()

    def _find_probes(self) -> None:
        """Find now what every call asks of its sizes, the same at every size.

        The typing of the walk that refuses where the native run does
        (:func:`loopty.refusal.walk_of`) and the accesses whose in-bounds
        fact the sizes leave open (:attr:`loopty.term.Term.access_check_sizes`),
        with the index arithmetic each size bounds
        (:attr:`loopty.term.Term.subscript_spans`) and the arithmetic of the
        conditions isl states (:attr:`loopty.term.Term.condition_spans`),
        which the first call made otherwise. One that raises is left to the
        call, which raises it where it did.
        """
        from loopty.isl_reading import declining
        from loopty.refusal import walk_of

        term = self._term
        with declining():
            walk_of(term).find_probes()
            try:
                term.access_check_sizes  # noqa: B018 - a cached property, made now
                term.subscript_spans  # noqa: B018 - a cached property, made now
                term.condition_spans  # noqa: B018 - a cached property, made now
            except Exception:  # noqa: BLE001 - raised again where a call asks it
                pass

    def _copy(self, **changes: Any) -> Compiled:
        """This call, sharing its build, with ``changes`` to its attributes."""
        other = object.__new__(Compiled)
        other.__dict__.update(self.__dict__)
        other.__dict__.update(changes)
        other._tls = threading.local()
        return other

    def _display(self) -> str:
        from loopty.schedule import Schedule

        if isinstance(self._source, Schedule):
            return repr(self._source)
        return self._term.name

    def _build(self, executor: Any) -> Any:
        """Generate and build the code now, where every argument's dtype is known.

        loopy builds on the first call otherwise; building here makes the call
        what it says, built once, and a kernel that cannot be built is refused
        where it is compiled and not where it is first run.
        """
        from loopty.executor import _quiet_parameter_finder
        from loopty.isl_reading import declining
        from loopty.refusal import naming_the_fix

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

    # {{{ the surface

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
        """The dtype the kernel reads each array argument as, by name.

        A ragged argument's is its values'; where its rows start is
        :attr:`offsets_dtypes`. An array passed in another dtype is refused,
        so these are the dtypes to make the arrays in, once.
        """
        from loopty.term import ArrType

        return {
            name: self._plan.dtypes[name]
            for name, typ in self._plan.types.items()
            if isinstance(typ, ArrType) and name in self._plan.dtypes
        }

    @property
    def offsets_dtypes(self) -> dict[str, np.dtype]:
        """The dtype the kernel reads where each ragged argument's rows start in.

        That of the offsets argument the lowering flattens it through: the
        sort of an offsets parameter the kernel declares (``Nat``, 64 bits),
        or 32 bits for the one the lowering adds.
        """
        return {
            name: self._plan.dtypes[offsets]
            for name, offsets in self._lowering.ragged.items()
            if name in self._plan.types and offsets in self._plan.dtypes
        }

    def checking_once(self, *names: str) -> Compiled:
        """This call, checking ``names`` on first use of each buffer only.

        The arguments named are checked the first time a call passes a given
        array for them, and assumed unchanged on the calls after that pass the
        same array: for a tree built once and applied many times, whose index
        arrays the contract would otherwise read at every call. A new array,
        a new counts or offsets array beside it, or new bounds (new sizes) is
        checked again. The rows :meth:`facts` gives these arguments read
        *assumed*: their values are taken on trust between the first call and
        the next one with another array. With no names, every argument whose
        values a call checks is checked so. The build is shared.
        """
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

    @property
    def contract(self) -> tuple[str, ...]:
        """The argument contract, a line per argument whose values a call checks.

        ``lst: rows laid out by its offsets, rows as long as cnt says, in
        bounds, checked on the device at every call (tested)``, or, for an
        argument :meth:`checking_once` names, ``... checked on first use of
        this buffer, assumed unchanged since (assumed)``.
        """
        return tuple(
            f"{fact.statement} ({fact.status.value})" for fact in self.facts()
        )

    def facts(self) -> list[Any]:
        """The argument contract as ledger facts, one per argument checked.

        ``tested`` for an argument checked at every call, on the device or on
        the host, and ``assumed`` for one :meth:`checking_once` names, whose
        values are checked on first use of a buffer and taken on trust after.
        """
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

    # }}}

    # {{{ a call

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
        base_executor: Any,
        base_kernel: Any,
    ) -> Any:
        """Return the cached executor for ``(strided_ranks, offset_dtypes)``."""
        if not strided_ranks and not offset_dtypes:
            return base_executor
        vkey = (strided_ranks, offset_dtypes)
        with self._lock:
            found = self._variants.get(vkey)
            if found is not None:
                return found
            variant_kernel = _with_variant(base_kernel, strided_ranks, offset_dtypes)
            if self._context is not None:
                ex = variant_kernel.executor(_inner_context(self._context))
            else:
                ex = variant_kernel.executor()
            self._build(ex)
            self._variants[vkey] = ex
            return ex

    def __call__(
        self, /, queue: Any = None, wait_for: Any = None, **arguments: Any
    ) -> dict[str, Any]:
        """Enqueue the kernel on ``arguments``, by name; return the outputs.

        The outputs are the arrays passed for them, written in place, by name.
        On OpenCL, ``queue=`` overrides the default queue (or supplies one when
        compiled with a ``pyopencl.Context``); if omitted on a context-bound
        call, the queue is inferred from the first device array.
        """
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
        auto_events: bool = True,
        **kwargs: Any,
    ) -> Any:
        """Enqueue the kernel on ``queue`` and return the ``cl.Event`` directly.

        When ``auto_events=True`` (the default), pending ``cla.Array.events``
        are collected from all device-array arguments (including inside
        :class:`Rows` and sequences), combined with explicit ``wait_for``, and
        the returned ``cl.Event`` is attached via ``arr.add_event(evt)`` onto
        every output device array without allocating an output ``dict``.
        """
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
    ) -> Any:
        from loopty.contract import check_arguments, resolve_sizes
        from loopty.executor import _quiet_parameter_finder
        from loopty.isl_reading import declining
        from loopty.refusal import naming_the_fix

        term, lowering = self._term, self._lowering
        q = self._resolve_call_queue(queue, arguments)
        launch_wait: list[Any] = _normalize_wait_for(wait_for)
        if auto_events and self._context is not None:
            _collect_arg_events(arguments, launch_wait)
        supplied = self._supplied(arguments, q, launch_wait)
        key = None if skip_contract else self._layout_key(supplied)
        checked = self._checked
        strided_ranks: tuple[tuple[str, int], ...] = ()
        offset_dtypes: tuple[tuple[str, np.dtype], ...] = ()
        if key is not None and checked is not None and checked[0] == key:
            # The checks read nothing but what the key holds, and passed on it.
            sizes, strided_ranks, offset_dtypes = checked[1], checked[2], checked[3]
        else:
            strided_ranks, offset_dtypes = self._require_layout(supplied)
            if not skip_contract:
                check_arguments(
                    dict(term.params),
                    supplied,
                    self._offsets_args,
                    written=lowering.results,
                    deferred_counts=term.deferred_counts,
                    checks=self._contract.for_call(
                        queue=q, wait_for=_dedup_events(launch_wait)
                    ),
                )
            sizes = resolve_sizes(dict(term.params), supplied)
            if key is not None:
                self._checked = (key, sizes, strided_ranks, offset_dtypes)
        sized = self._sized_at(sizes, supplied, q)
        if sized["refusal"] is _NEEDS_VALUES:
            self._say_slow(sized, sizes)
            self._refuse_on_values(supplied)
        call, flags = self._call(supplied, sized, q, launch_wait)
        base_executor = sized.get("executor") or self._executor
        base_kernel = sized.get("kernel") or self._kernel
        executor = self._variant_executor(
            strided_ranks, offset_dtypes, base_executor, base_kernel
        )
        effective_wait = _dedup_events(launch_wait)
        with declining(), naming_the_fix(lowering), _quiet_parameter_finder():
            if self._context is not None:
                event, _out = executor(q, wait_for=effective_wait, **call)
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
                raised = held.get(queue=q) if self._context is not None else held
                if np.asarray(raised).reshape(-1)[0]:
                    # A checked point of a program: the statements after it did not
                    # run, as natively.
                    raise ValueError(message)
        if auto_events and self._context is not None and event is not None:
            _attach_output_event(supplied, lowering.results, event)
        if return_outputs:
            return {name: supplied[name] for name in lowering.results}
        return event

    def _layout_key(self, supplied: Mapping[str, Any]) -> tuple[Any, ...] | None:
        """What the checks of a host call read, where they read nothing else.

        For a call on the host whose arguments are numpy arrays and numbers,
        none of whose values the contract checks (an index array's bounds, a
        ``Nat``'s sign): each array's address, shape, strides, dtype and
        whether it may be written, and each number. Every check such a call
        makes (layout, dtypes, shapes, sizes, storage shared between
        arguments) is a function of these, so a call with the key of the last
        one that passed passes them too, and is not checked again. ``None``
        for any other call, which is checked in full.
        """
        from loopty.term import ArrType

        if self._context is not None:
            return None
        parts: list[Any] = []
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
            elif isinstance(value, int | float | np.number) and not isinstance(
                value, bool | np.bool_
            ):
                parts.append((name, type(value), value))
            else:
                return None
        return tuple(parts)

    def prepare(self, **arguments: Any) -> Prepared:
        """Check this call once and reuse it on the same host arrays.

        ``step = call.prepare(x=x, y=y)`` makes every check a call makes (the
        argument contract, the sizes, the layout), runs the kernel once, and
        returns a :class:`Prepared` call: calling it, ``step()``, runs the
        kernel again on the same arrays. A direct binding still guards buffer
        layout and permissions on every invocation. For a kernel
        applied many times to arrays refilled in place, where the checks of an
        ordinary call cost more than the kernel. The caller promises what
        :meth:`checking_once` assumes, for every argument: the values of the
        arrays a call checks (index arrays, counts, offsets) do not change
        between runs; refilling the other arrays in place is what the
        prepared call is for. It keeps the arrays alive. Host builds only.

        Refused where a call's safety rests on the argument values, which a
        prepared call would not ask again (an access the facts leave to the
        values): make that ordinary call instead.
        """
        if self._context is not None:
            raise ValueError(
                f"{self._display()} runs on a device; prepare() is for a host "
                "build. A device call enqueues on its queue already"
            )
        from loopty.contract import check_arguments, resolve_sizes
        from loopty.executor import _quiet_parameter_finder
        from loopty.isl_reading import declining
        from loopty.refusal import naming_the_fix

        term, lowering = self._term, self._lowering
        supplied = self._supplied(arguments, None, [])
        self._require_layout(supplied)
        check_arguments(
            dict(term.params),
            supplied,
            self._offsets_args,
            written=lowering.results,
            deferred_counts=term.deferred_counts,
            checks=self._contract,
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
        executor = sized.get("executor") or self._executor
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
        from loopty.contract import counts_family
        from loopty.term import ArrType

        typ = self._plan.types.get(name)
        if not isinstance(typ, ArrType) or not any(typ.ragged):
            return False
        family = counts_family(typ)
        return family is not None and family not in self._plan.types

    def _require_layout(
        self, supplied: Mapping[str, Any]
    ) -> tuple[tuple[tuple[str, int], ...], tuple[tuple[str, np.dtype], ...]]:
        """Validate argument layouts and return ``(strided_ranks, offset_dtypes)``.

        On OpenCL, dense ``pyopencl.array.Array`` views with element-aligned
        offsets and strides (positive or negative) are accepted via lazy
        strided kernel specialization, and synthetic ragged offsets accept both
        ``int32`` and ``int64``.
        """
        from loopty.arr import Arr
        from loopty.term import ArrType

        plan = self._plan
        device = self._context is not None
        strided: dict[str, int] = {}
        offset_overrides: dict[str, np.dtype] = {}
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
                self._require_domain(name, typ, value)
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
                self._require_array(name, values, typ, allow_strided=False)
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
            if self._require_array(name, value, typ, allow_strided=device):
                strided[name] = len(typ.axes)
        return tuple(sorted(strided.items())), tuple(sorted(offset_overrides.items()))

    def _here(self) -> str:
        if self._context is not None:
            return ", both arrays on the queue's device"
        return ", both numpy arrays"

    def _require_array(
        self, name: str, array: Any, typ: Any, *, allow_strided: bool = False
    ) -> bool:
        """Validate ``array`` for ``name``; return if strided dispatch is needed."""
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
        if want is not None and got != want:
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
        return is_strided

    @staticmethod
    def _require_device_offset(label: str, array: Any, dtype: np.dtype) -> None:
        """Refuse an OpenCL array offset that cannot be passed as an element index."""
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
        elements = offset // dtype.itemsize
        if elements >= 2**31:
            raise TypeError(
                f"the argument {label} starts {elements} elements into its buffer, "
                "past the 32-bit offset range the kernel indexes with. A compiled "
                "call does not copy its arguments: pass an array within 32-bit "
                "element offset range"
            )

    @staticmethod
    def _what(array: Any) -> str:
        from loopty.arr import Arr

        if isinstance(array, Arr):
            return "an Arr, on the host"
        if isinstance(array, np.ndarray) or on_a_device(array):
            return _where(array)
        return f"a {type(array).__name__}"

    def _dtype_refusal(self, name: str, got: np.dtype, want: np.dtype, typ: Any) -> str:
        from loopty.contract import _shown_sort, integral_sort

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

    def _require_domain(self, name: str, typ: Any, value: Any) -> None:
        from loopty.arr import Arr

        if self._context is not None:
            raise TypeError(
                f"the argument {name} is an array over the domain {typ.domain}, "
                "which a compiled call on a device does not take yet: its cells "
                "are laid out by the domain on the host. Run the schedule with "
                "LoopyExecutor(queue=queue).run(...)"
            )
        if not (isinstance(value, Arr) and value.domain is not None):
            return  # the contract names what an array over a domain needs
        self._require_array(name, value.numpy(), typ)

    # }}}

    # {{{ what the sizes decide, kept per size

    def _sized_at(
        self, sizes: Mapping[str, int], supplied: Mapping[str, Any], queue: Any
    ) -> dict[str, Any]:
        """What a call at ``sizes`` needs beside its arrays, made once per size.

        The layouts of the program's arrays over domains, their tables of
        rows and lengths, the sizes the kernel takes as values, the checks of
        the sizes (assumptions, allocations, and :func:`refuse_where_native_does
        <loopty.refusal.refuse_where_native_does>` from the sizes alone), and
        on the C target the kernel with a program's arrays on the heap and its
        executor.
        """
        from loopty.arr import Arr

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
        from loopty.contract import made_extents, made_fibers
        from loopty.executor import (
            _check_assumptions,
            _declared_layouts,
            _off_the_stack,
        )
        from loopty.isl_reading import declining
        from loopty.refusal import NeedsHostValues, refuse_where_native_does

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
        made: dict[str, Any] = {
            "layouts": layouts, "values": values, "refusal": refused,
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
        """The executor of the kernel with the arrays ``moved`` on the heap, built once.

        Its code is the same at every size at which the same arrays are moved:
        their shapes stay symbolic, and only an array with no cells at the
        sizes stays on the stack (:func:`loopty.lower.heap_temporaries`).
        ``at`` is a call's arguments and the lengths of its arrays, or
        ``None`` for every array moved.
        """
        from loopty.executor import _off_the_stack, _quiet_parameter_finder
        from loopty.isl_reading import declining
        from loopty.refusal import naming_the_fix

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
                    executor = kernel.executor()
                self._build(executor)
                self._heaps[moved] = executor
            return executor

    def _say_slow(self, sized: Mapping[str, Any], sizes: Mapping[str, int]) -> None:
        """Say once per compiled call that it replays the body (:class:`SlowCall`)."""
        if self._said_slow[0]:
            return
        self._said_slow[0] = True
        import warnings

        from loopty.refusal import (
            _listed,
            _said,
            resting_accesses,
            undecided_accesses,
            wrapping_conditions,
            wrapping_spans,
        )

        term = self._term
        stmt = sized.get("replayed_for", term.name)
        causes = []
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
        why = ". It also checks ".join(causes)
        warnings.warn(
            SlowCall(
                f"{self._display()}: a call at these sizes runs the body in "
                f"Python on its arguments before the kernel, to check {why}"
            ),
            stacklevel=3,
        )

    def _refuse_on_values(self, supplied: Mapping[str, Any]) -> None:
        """A call whose refusal question its values decide: the host's, or none.

        On the host the body is replayed on the arguments, as
        :meth:`~loopty.executor.LoopyExecutor.run` does; on a device that
        would copy every argument to the host, and the call is refused.
        """
        from loopty.isl_reading import declining
        from loopty.refusal import refuse_where_native_does

        if self._context is not None:
            raise ValueError(
                f"{self._term.name} has an access or a conversion whose safety "
                "its argument values decide at these sizes, which the native "
                "run checks by running the body on them. A compiled call on a "
                "device does not copy its arguments to the host to do that: "
                "run it with LoopyExecutor(queue=queue).run(...) on numpy "
                "arrays, or state the bound that decides it (lanky check "
                "names the access)"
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

    # }}}

    # {{{ the kernel's arguments

    def _call(
        self,
        supplied: Mapping[str, Any],
        sized: Mapping[str, Any],
        queue: Any,
        launch_wait: list[Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """The kernel's arguments for one call, and the flags of its checked points.

        :meth:`loopty.executor.ArgumentPlan.host_call` without a conversion:
        each array as it was passed, a :class:`Rows` as its values and its
        offsets, an :class:`~loopty.arr.Arr` as its buffer. Helper device
        allocations/transfers append their events to ``launch_wait`` for
        out-of-order queue safety.
        """
        from loopty.arr import Arr
        from loopty.executor import _as_scalar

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
            elif isinstance(value, np.ndarray) or on_a_device(value):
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
                # reaches (loopty.executor._pad_empty_arrays); the caller's
                # array stays as it was passed.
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
        from loopty.arr import Arr
        from loopty.device_contract import row_lengths

        value = supplied[owner]
        dtype = self._plan.dtypes.get(name, np.dtype(np.int64))
        if isinstance(value, Rows) and value.on_device:
            return row_lengths(queue, value, dtype, wait_for=launch_wait or None)
        if isinstance(value, Rows):
            return np.diff(value.offsets).astype(dtype)
        if isinstance(value, Arr) and value.is_ragged:
            return value.counts.astype(dtype)
        raise ValueError(f"the ragged argument {owner} needs its physical row offsets")

    # }}}


class PolymorphicCompiled:
    """Auto-dispatching compiled callable for generic ``DType`` / ``Const`` schedules.

    Exposes the same interface as :class:`Compiled`:
    ``__call__(..., queue=..., wait_for=..., **args)``,
    ``launch(queue, *args, wait_for=..., auto_events=..., **kwargs)``,
    ``.checking_once(...)``, ``.last_event``, and ``.specialize(...)``.
    Concrete specializations are inferred from runtime arguments and cached
    lazily per ``(context, device, dtypes, consts)``.
    """

    def __init__(
        self,
        schedule: Any,
        ctx_or_queue: Any = None,
        *,
        _once: tuple[str, ...] = (),
        _once_all: bool = False,
    ) -> None:
        self._schedule = schedule
        self._source = schedule._source
        self._target = schedule.target
        self._ctx_or_queue = ctx_or_queue
        self._once = tuple(_once)
        self._once_all = bool(_once_all)
        self._pos_names = _positional_names(schedule._source)
        self._cache: dict[tuple[Any, ...], Compiled] = {}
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

    def checking_once(self, *names: str) -> PolymorphicCompiled:
        """Return a copy forwarding ``checking_once(*names)`` to specializations."""
        if not names:
            return PolymorphicCompiled(
                self._schedule,
                self._ctx_or_queue,
                _once=self._once,
                _once_all=True,
            )
        merged = tuple(dict.fromkeys((*self._once, *names)))
        return PolymorphicCompiled(
            self._schedule,
            self._ctx_or_queue,
            _once=merged,
            _once_all=self._once_all,
        )

    def specialize(
        self, mapping: Mapping[Any, Any] | None = None, /, **bindings: Any
    ) -> Compiled | PolymorphicCompiled:
        """Bind some or all ``DType`` / ``Const`` parameters and compile."""
        spec_sched = self._schedule.specialize(mapping, **bindings)
        compiled = spec_sched.compiled(self._ctx_or_queue)
        if self._once_all:
            compiled = compiled.checking_once()
        elif self._once:
            compiled = compiled.checking_once(*self._once)
        return compiled

    def _get_compiled(
        self, type_bindings: Mapping[Any, Any], const_values: Mapping[str, Any]
    ) -> Compiled:
        key = (
            tuple(sorted((dt.name, val) for dt, val in type_bindings.items())),
            tuple(sorted(const_values.items())),
        )
        with self._lock:
            found = self._cache.get(key)
            if found is not None:
                return found
            spec_sched = self._schedule.specialize(type_bindings, **const_values)
            compiled = Compiled(spec_sched, self._ctx_or_queue)
            if self._once_all:
                compiled = compiled.checking_once()
            elif self._once:
                compiled = compiled.checking_once(*self._once)
            self._cache[key] = compiled
            return compiled

    def _prepare_dispatch(
        self,
        queue: Any,
        wait_for: Any,
        arguments: Mapping[str, Any],
    ) -> tuple[Compiled, dict[str, Any], list[Any]]:
        import inspect

        from loopty.specialize import infer_type_bindings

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

    def __call__(
        self, /, queue: Any = None, wait_for: Any = None, **arguments: Any
    ) -> dict[str, Any]:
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
        auto_events: bool = True,
        **kwargs: Any,
    ) -> Any:
        """Dispatch to the matching specialization and return its ``cl.Event``."""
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


def _bind_host(executor, call):
    """Freeze one Loopy C invocation after the checked run.

    Ask the actual generated invoker for ABI order and inferred sizes. Only
    bind a single direct call on the original buffers. More elaborate launch
    plans, packing, copied arguments and unknown Loopy APIs keep the executor.
    """
    from loopy.target.c import c_execution as host

    try:
        if type(executor) is not host.CExecutor or executor.packing_controller:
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


class _Direct:
    """One checked ABI binding. Keep the library and array owners alive."""

    def __init__(self, fn, pointers, buffers, source):
        self.fn = fn
        self.pointers = pointers
        self.buffers = buffers
        self.source = source

    def __call__(self):
        _check_buffers(self.buffers)
        self.fn(*self.pointers)


def _check_buffers(buffers, borrow=c_char.from_buffer):
    # Borrow a single byte to query the current address of writable C arrays.
    # Never retain the view across calls. Even an array with the same shape
    # can have moved after a resize. Read-only inputs need the NumPy path.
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


class Prepared:
    """A host call on fixed arrays, checked once: :meth:`Compiled.prepare`.

    Calling it runs the kernel again on the arrays it was prepared with and
    returns the outputs, those arrays, by name. A program's checked point is
    still asked after every run, and a temporary the build keeps on the heap
    is zeroed before it, as an ordinary call does.
    """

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
