"""Stack-to-heap temporary promotion, ``lower`` entrypoint, and term registration."""

from __future__ import annotations

import math
import os
import sys
import warnings
import weakref
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import loopy as lp
import numpy as np
from loopy.symbolic import Reduction as LoopyReduction

from loopty.backends.lower.generic import lower_generic
from loopty.backends.targets import HostCVec, HostLanes, HostThreads
from loopty.ir.term import Term

if TYPE_CHECKING:
    from loopty.ir.layout import Layout

#: Default per-invocation C stack budget (256 KiB) for stack-allocated local arrays.
DEFAULT_MAX_STACK_BYTES = 256 * 1024


class StackLimitWarning(UserWarning):
    """Emitted when stack-allocated local arrays exceed ``LOOPTY_MAX_STACK_BYTES``."""


def max_stack_bytes() -> int:
    """Per-invocation C stack budget (bytes) from ``LOOPTY_MAX_STACK_BYTES``."""
    raw = os.environ.get("LOOPTY_MAX_STACK_BYTES")
    if raw is None or not raw.strip():
        return DEFAULT_MAX_STACK_BYTES
    try:
        value = int(raw.strip())
    except ValueError:
        warnings.warn(
            f"ignoring invalid LOOPTY_MAX_STACK_BYTES={raw!r}; "
            f"using default {DEFAULT_MAX_STACK_BYTES}",
            UserWarning,
            stacklevel=2,
        )
        return DEFAULT_MAX_STACK_BYTES
    return max(0, value)


def _static_stack_bytes(temporary: Any) -> int | None:
    """Exact static byte size of ``temporary``, or ``None`` if symbolic."""
    np_dt = getattr(temporary.dtype, "numpy_dtype", None)
    if np_dt is None or not temporary.shape:
        return None
    total = int(np_dt.itemsize)
    for extent in temporary.shape:
        if isinstance(extent, int | np.integer) and not isinstance(extent, bool):
            total *= max(0, int(extent))
        else:
            return None
    return total


def _stack_bytes_of(
    temporary: Any, sizes: Mapping[str, int] | None
) -> tuple[int | None, tuple[int, ...] | None]:
    """Return ``(nbytes, concrete_shape)`` of ``temporary`` at ``sizes`` (if known)."""
    np_dt = getattr(temporary.dtype, "numpy_dtype", None)
    if np_dt is None or not temporary.shape:
        return None, None
    static = _static_stack_bytes(temporary)
    if static is not None:
        shape = tuple(int(extent) for extent in temporary.shape)
        return static, shape
    if sizes is None:
        return None, None
    from loopty.ir.expr import eval_expr

    try:
        shape = tuple(int(eval_expr(extent, dict(sizes))) for extent in temporary.shape)
    except Exception:  # noqa: BLE001 - a size the call does not give
        return None, None
    if any(extent < 0 for extent in shape):
        return None, None
    return int(np_dt.itemsize) * math.prod(shape), shape


def _can_heap_promote_scoped(kernel_entry: Any, scoped: Any) -> bool:
    """Whether ``scoped`` can be safely promoted from C stack to a heap argument."""
    from loopy.kernel.data import ConcurrentTag

    if not scoped.scope:
        return True
    inames = getattr(kernel_entry, "inames", {})
    for iname_name, iname_obj in inames.items():
        if iname_name in scoped.scope or any(
            iname_name.startswith(f"{s}_") for s in scoped.scope
        ):
            for tag in getattr(iname_obj, "tags", ()):
                if isinstance(tag, ConcurrentTag | HostThreads | HostLanes | HostCVec):
                    return False
    return True


def _plan_heap_moves(
    kernel: Any, term: Term, sizes: Mapping[str, int] | None = None
) -> tuple[
    list[str],
    dict[str, tuple[tuple[int, ...], np.dtype]],
    dict[str, Any],
    list[tuple[str, int]],
    int,
]:
    """Choose temporaries to promote off the C stack and detect stack-limit breaches."""
    from loopty.ir.expr import eval_expr

    _kernel, _term, movable, scoped_stack, _made = _heap_entry(kernel, term)
    limit = max_stack_bytes()
    moving: list[str] = []
    allocations: dict[str, tuple[tuple[int, ...], np.dtype]] = {}
    all_temps: dict[str, Any] = dict(movable)

    for name, temporary in movable:
        if sizes is not None:
            try:
                shape = tuple(
                    int(eval_expr(extent, dict(sizes))) for extent in temporary.shape
                )
            except Exception:  # noqa: BLE001 - a size the call does not give
                continue
            if not all(extent > 0 for extent in shape):
                continue
            allocations[name] = (shape, temporary.dtype.numpy_dtype)
        moving.append(name)

    # Evaluate stack-resident scoped temporaries against LOOPTY_MAX_STACK_BYTES.
    # Top-level symbolic scoped temps have unbounded VLA stack sizes and are
    # always promoted; oversized or cumulatively oversized promotable scoped
    # temps are auto-promoted to heap; non-promotable (OpenMP-parallel) ones warn.
    resident: list[tuple[str, Any, Any, bool, int | None, tuple[int, ...] | None]] = []
    for name, temporary, scoped, promotable in scoped_stack:
        all_temps[name] = temporary
        static_bytes = _static_stack_bytes(temporary)
        nbytes, concrete_shape = _stack_bytes_of(temporary, sizes)
        if not scoped.scope and static_bytes is None and promotable:
            if sizes is not None:
                if concrete_shape is None or not all(e > 0 for e in concrete_shape):
                    continue
                allocations[name] = (concrete_shape, temporary.dtype.numpy_dtype)
            moving.append(name)
            continue
        if nbytes is not None and nbytes > limit and promotable:
            if sizes is not None:
                if concrete_shape is None or not all(e > 0 for e in concrete_shape):
                    continue
                allocations[name] = (concrete_shape, temporary.dtype.numpy_dtype)
            moving.append(name)
            continue
        resident.append((name, temporary, scoped, promotable, nbytes, concrete_shape))

    known_resident = [
        (idx, item)
        for idx, item in enumerate(resident)
        if item[4] is not None and item[4] > 0
    ]
    total_stack = sum(item[4] for _idx, item in known_resident if item[4] is not None)
    promoted_idxs: set[int] = set()
    if total_stack > limit:
        # Auto-promote the largest promotable stack arrays first until within budget.
        promotable_known = sorted(
            ((idx, item) for idx, item in known_resident if item[3]),
            key=lambda pair: pair[1][4] or 0,
            reverse=True,
        )
        for idx, item in promotable_known:
            if total_stack <= limit:
                break
            name, temporary, _scoped, _promotable, nbytes, concrete_shape = item
            if sizes is not None:
                if concrete_shape is None or not all(e > 0 for e in concrete_shape):
                    continue
                allocations[name] = (concrete_shape, temporary.dtype.numpy_dtype)
            moving.append(name)
            promoted_idxs.add(idx)
            total_stack -= nbytes or 0

    remaining_over: list[tuple[str, int]] = []
    if total_stack > limit:
        for idx, item in known_resident:
            if idx not in promoted_idxs and item[4] is not None:
                remaining_over.append((item[0], item[4]))

    return moving, allocations, all_temps, remaining_over, limit


def heap_temporaries(
    kernel: Any, term: Term, sizes: Mapping[str, int] | None = None
) -> tuple[Any, dict[str, tuple[tuple[int, ...], np.dtype]]]:
    """``kernel`` with a program's arrays off the C stack, and what to allocate."""
    _kernel, _term, _movable, _scoped_stack, made = _heap_entry(kernel, term)
    moving, allocations, all_temps, remaining_over, limit = _plan_heap_moves(
        kernel, term, sizes
    )
    if remaining_over:
        total = sum(nb for _n, nb in remaining_over)
        names_desc = ", ".join(
            f"{n} ({nb / 1024:.1f} KiB)" for n, nb in remaining_over
        )
        warnings.warn(
            f"{term.name}: stack-allocated local array(s) {names_desc} require "
            f"{total:,} bytes ({total / 1024:.1f} KiB), exceeding "
            f"LOOPTY_MAX_STACK_BYTES={limit:,} bytes ({limit / 1024:.1f} KiB) "
            "and cannot be auto-promoted to heap because they are private to a "
            "parallel loop. Consider lowering tile size, moving storage to a "
            "top-level local(...) array, or raising LOOPTY_MAX_STACK_BYTES.",
            StackLimitWarning,
            stacklevel=3,
        )
    if not moving:
        return kernel, allocations
    key = tuple(moving)
    heaped = made.get(key)
    if heaped is None:
        heaped = _moved_off_the_stack(kernel, all_temps, key)
        made[key] = heaped
    return heaped, allocations


#: For a kernel and a term, by their ids: each by a weak reference, so that
_HEAP: dict[
    tuple[int, int],
    tuple[
        Any,
        Any,
        tuple[tuple[str, Any], ...],
        tuple[tuple[str, Any, Any, bool], ...],
        dict,
    ],
] = {}


def _heap_entry(
    kernel: Any, term: Term
) -> tuple[
    Any,
    Any,
    tuple[tuple[str, Any], ...],
    tuple[tuple[str, Any, Any, bool], ...],
    dict,
]:
    """The kept :data:`_HEAP` entry of ``kernel`` and ``term``, made if need be."""
    key = (id(kernel), id(term))
    entry = _HEAP.get(key)
    if entry is not None and entry[0]() is kernel and entry[1]() is term:
        return entry
    flags = dict(term.checks)
    kernel_entry = kernel.default_entrypoint
    touched: set[str] = set()
    for insn in kernel_entry.instructions:
        touched |= insn.dependency_names()
        touched |= set(insn.assignee_var_names())
    movable: list[tuple[str, Any]] = []
    scoped_stack: list[tuple[str, Any, Any, bool]] = []
    scoped_by_name = {st.name: st for st in term.scoped_temporaries}
    for name, _typ in term.temporaries:
        temporary = kernel_entry.temporary_variables.get(name)
        if (
            name in flags
            or name not in touched
            or temporary is None
            or temporary.address_space != lp.AddressSpace.PRIVATE
            or not temporary.shape
            or getattr(temporary.dtype, "numpy_dtype", None) is None
            or getattr(temporary, "base_storage", None) is not None
        ):
            continue
        scoped = scoped_by_name.get(name)
        if scoped is not None:
            promotable = _can_heap_promote_scoped(kernel_entry, scoped)
            scoped_stack.append((name, temporary, scoped, promotable))
            continue
        movable.append((name, temporary))
    if len(_HEAP) >= 256:
        _HEAP.clear()
    entry = (
        _referent(kernel),
        _referent(term),
        tuple(movable),
        tuple(scoped_stack),
        {},
    )
    _HEAP[key] = entry
    try:
        # The kernels made from this one are its own: they go with it.
        weakref.finalize(kernel, _HEAP.pop, key, None)
    except TypeError:
        pass
    return entry


def _referent(obj: Any) -> Any:
    """A weak reference to ``obj``; a strong one where it takes none."""
    try:
        return weakref.ref(obj)
    except TypeError:
        return lambda: obj


def movable_temporaries(kernel: Any, term: Term) -> tuple[str, ...]:
    """The arrays :func:`heap_temporaries` moves off the stack where none is empty."""
    moving, _allocs, _temps, _over, _limit = _plan_heap_moves(kernel, term, None)
    return tuple(moving)


def _moved_off_the_stack(
    kernel: Any, temporaries: Mapping[str, Any], names: Sequence[str]
) -> Any:
    """``kernel`` with the private temporaries ``names`` made arguments."""
    entry = kernel.default_entrypoint
    moved = {
        name: lp.GlobalArg(
            name,
            temporaries[name].dtype,
            shape=temporaries[name].shape,
            dim_tags=temporaries[name].dim_tags,
            is_input=True,
            is_output=False,
        )
        for name in names
    }
    entry = entry.copy(
        args=[*entry.args, *moved.values()],
        temporary_variables={
            name: temporary
            for name, temporary in entry.temporary_variables.items()
            if name not in moved
        },
    )
    return kernel.with_kernel(entry)


def lower(
    term: Term,
    target: str = "c",
    layouts: Mapping[str, str | Layout] | None = None,
    *,
    fast_math: bool = False,
    math_policy: Any = None,
) -> Any:
    """Build the loopy kernel for ``term`` on ``target``."""
    lower_pkg = sys.modules.get("loopty.backends.lower")
    fn = (
        getattr(lower_pkg, "lower_generic", lower_generic)
        if lower_pkg is not None
        else lower_generic
    )
    return fn(
        term,
        target,
        layouts,
        fast_math=fast_math,
        math_policy=math_policy,
    ).kernel


def _register_term_lowering() -> None:
    """Tell lanky how loopty turns its ``Sum`` term into a loopy reduction."""
    try:
        from lanky.plugins import registry
        from lanky.terms import Sum
    except ImportError:  # pragma: no cover - lanky is a hard dependency
        return

    def lower_sum(expr: Any, rec: Any = None) -> Any:
        inames = tuple(binder.name for binder, _domain in expr.binders)
        body = expr.body if rec is None else rec(expr.body)
        return LoopyReduction("sum", inames, body)

    registry.term_lowerings.setdefault(Sum, lower_sum)

