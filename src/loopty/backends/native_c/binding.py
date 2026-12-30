# SPDX-License-Identifier: MIT
"""Host scratch buffers, schedule binding metadata, and bound C kernel calls."""

from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np

    from loopty.backends.native_c.compiler import CParamSpec
    from loopty.backends.native_c.kernel import NativeCKernel
    from loopty.schedule import Schedule


# {{{ HostScratchPool


class HostScratchPool:
    """Reusable aligned host scratch buffer pool avoiding ``mmap``/page-fault churn.

    Each named *slot* owns a byte buffer aligned to *alignment* bytes (default
    64 bytes for AVX-512 cache-line alignment) that grows monotonically on
    demand and is re-viewed as any contiguous shape/dtype on subsequent calls.
    """

    def __init__(self, *, alignment: int = 64) -> None:
        if alignment <= 0 or (alignment & (alignment - 1)) != 0:
            raise ValueError(
                f"alignment must be a positive power of two, got {alignment}"
            )
        self._alignment = int(alignment)
        self._bufs: dict[str, Any] = {}

    @property
    def alignment(self) -> int:
        """Byte alignment guaranteed for every non-empty buffer view."""
        return self._alignment

    @property
    def slots(self) -> tuple[str, ...]:
        """Names of currently allocated scratch slots."""
        return tuple(self._bufs.keys())

    @property
    def total_bytes(self) -> int:
        """Total live byte capacity retained across all slots."""
        return sum(int(buf.nbytes) for buf in self._bufs.values())

    def __len__(self) -> int:
        return len(self._bufs)

    def __contains__(self, slot: object) -> bool:
        return slot in self._bufs

    def clear(self, slot: str | None = None) -> None:
        """Release *slot*, or release all scratch slots when *slot* is ``None``."""
        if slot is None:
            self._bufs.clear()
        else:
            self._bufs.pop(slot, None)

    def get(
        self,
        slot: str,
        shape: tuple[int, ...] | int,
        dtype: Any,
        *,
        zero: bool = False,
    ) -> np.ndarray:
        """Return an aligned C-contiguous view of *slot* with *shape* and *dtype*."""
        import numpy as np

        norm_shape = (int(shape),) if isinstance(shape, int) else tuple(
            int(d) for d in shape
        )
        dt = np.dtype(dtype)
        n_elems = int(math.prod(norm_shape))
        nbytes = n_elems * dt.itemsize
        if nbytes == 0:
            return np.empty(norm_shape, dtype=dt)
        raw = self._bufs.get(slot)
        if raw is None or raw.nbytes < nbytes:
            align = self._alignment
            backing = np.empty(nbytes + align, dtype=np.uint8)
            offset = (-int(backing.ctypes.data)) & (align - 1)
            raw = backing[offset : offset + nbytes]
            self._bufs[slot] = raw
        view = raw[:nbytes].view(dt).reshape(norm_shape)
        if zero:
            view.fill(0)
        return view


# }}}


# {{{ Metadata extraction from Schedule


def _parse_affine_extent(
    expr: Any,
) -> tuple[tuple[tuple[str, int], ...], int] | None:
    """Decompose an integer-linear extent expression into ``(coeffs, const)``.

    Returns ``(((sym, coeff), ...), const)`` representing
    ``sum(coeff * sym) + const``, or ``None`` if *expr* is not affine with
    integer coefficients.
    """
    if isinstance(expr, bool):
        return None
    if isinstance(expr, int):
        return (), int(expr)

    from loopty.ir.expr import (
        ADD_TYPES,
        PRODUCT_TYPES,
        VAR_TYPES,
    )

    def _walk(node: Any) -> tuple[dict[str, int], int] | None:
        if isinstance(node, bool):
            return None
        if isinstance(node, int):
            return {}, int(node)
        if hasattr(node, "item") and type(node).__module__ == "numpy":
            val = node.item()
            if isinstance(val, int) and not isinstance(val, bool):
                return {}, int(val)
            return None
        if isinstance(node, VAR_TYPES):
            return {node.name: 1}, 0
        if isinstance(node, ADD_TYPES):
            coeffs: dict[str, int] = {}
            const = 0
            for child in node.children:
                part = _walk(child)
                if part is None:
                    return None
                c_map, c_const = part
                const += c_const
                for sym, coeff in c_map.items():
                    new_val = coeffs.get(sym, 0) + coeff
                    if new_val == 0:
                        coeffs.pop(sym, None)
                    else:
                        coeffs[sym] = new_val
            return coeffs, const
        if isinstance(node, PRODUCT_TYPES):
            coeffs = {}
            const = 1
            for child in node.children:
                part = _walk(child)
                if part is None:
                    return None
                c_map, c_const = part
                if not c_map:
                    if c_const == 0:
                        return {}, 0
                    const *= c_const
                    for sym in list(coeffs):
                        coeffs[sym] *= c_const
                elif not coeffs:
                    if const == 0:
                        return {}, 0
                    scale = const
                    coeffs = {sym: coeff * scale for sym, coeff in c_map.items()}
                    const = c_const * scale
                else:
                    return None
            return coeffs, const
        return None

    parsed = _walk(expr)
    if parsed is None:
        return None
    coeffs_map, const_val = parsed
    sorted_coeffs = tuple(
        (sym, coeff) for sym, coeff in sorted(coeffs_map.items()) if coeff != 0
    )
    return sorted_coeffs, const_val


def _extent_free_names(expr: Any) -> tuple[str, ...]:
    """Return sorted free variable names appearing in an axis extent expression."""
    if isinstance(expr, int | bool):
        return ()
    name = getattr(expr, "name", None)
    if isinstance(name, str):
        return (name,)
    try:
        from lanky.terms import free_variables

        return tuple(sorted(free_variables(expr)))
    except Exception:  # noqa: BLE001
        return ()


def _render_extent(expr: Any) -> str:
    """Render an axis extent expression cleanly for diagnostics."""
    try:
        from lanky.terms import render

        return str(render(expr))
    except Exception:  # noqa: BLE001
        return str(expr)


def _build_schedule_binding_metadata(
    sched: Schedule,
    c_params: Sequence[CParamSpec],
) -> tuple[
    dict[str, tuple[str, int]],
    dict[str, tuple[tuple[str, int], ...]],
    tuple[tuple[str, int, tuple[tuple[str, int], ...], int, str], ...],
    dict[str, tuple[tuple[str, int, str], ...]],
    dict[str, str],
    tuple[str, ...],
    dict[str, tuple[tuple[Any, ...], Any]],
    frozenset[str],
]:
    """Extract symbolic size sources, affine extents, ragged maps, and heap temps."""
    c_param_names = {p.name for p in c_params}
    term_param_names = tuple(name for name, _ in sched.term.params)
    term_param_set = set(term_param_names)
    written_set = frozenset(getattr(sched.lowering, "results", ()) or ())

    ragged_map: dict[str, str] = dict(getattr(sched.lowering, "ragged", {}) or {})
    offset_to_ragged: dict[str, str] = {}
    for arr_name, off_name in ragged_map.items():
        if off_name in c_param_names and off_name not in offset_to_ragged:
            offset_to_ragged[off_name] = arr_name

    # Map symbolic dimension names -> primary (param_name, axis_idx) AND all
    # (param_name, axis_idx) occurrences for shape consistency verification.
    # axis_idx == -1 means read len(offsets) - 1 from a ragged Rows/Arr argument.
    size_sources: dict[str, tuple[str, int]] = {}
    all_size_occ: dict[str, list[tuple[str, int]]] = {}
    fallback_ragged_sources: dict[str, tuple[str, int]] = {}
    affine_extents: list[tuple[str, int, tuple[tuple[str, int], ...], int, str]] = []
    size_expr_refs_mut: dict[str, list[tuple[str, int, str]]] = {}

    for pname, ptype in sched.term.params:
        axes = getattr(ptype, "axes", None)
        ragged_flags = getattr(ptype, "ragged", None)
        if axes is None:
            continue
        is_ragged_arr = bool(ragged_flags and any(ragged_flags))
        for ax_idx, ax in enumerate(axes):
            if ragged_flags and ragged_flags[ax_idx]:
                continue
            if is_ragged_arr and ax_idx != 0:
                continue
            src_ax = -1 if (is_ragged_arr and ax_idx == 0) else ax_idx
            dim_name = getattr(ax, "name", None)
            if isinstance(dim_name, str) and dim_name:
                if dim_name in term_param_set:
                    continue
                src = (pname, src_ax)
                all_size_occ.setdefault(dim_name, []).append(src)
                size_expr_refs_mut.setdefault(dim_name, []).append(
                    (pname, src_ax, dim_name)
                )
                if is_ragged_arr:
                    if dim_name not in fallback_ragged_sources:
                        fallback_ragged_sources[dim_name] = src
                elif dim_name not in size_sources:
                    size_sources[dim_name] = src
                continue
            if isinstance(ax, int | bool):
                continue
            rendered = _render_extent(ax)
            for sym in _extent_free_names(ax):
                if sym not in term_param_set:
                    size_expr_refs_mut.setdefault(sym, []).append(
                        (pname, src_ax, rendered)
                    )
            parsed = _parse_affine_extent(ax)
            if parsed is not None:
                coeffs, const = parsed
                if coeffs:
                    affine_extents.append((pname, src_ax, coeffs, const, rendered))

    for dim_name, src in fallback_ragged_sources.items():
        size_sources.setdefault(dim_name, src)

    # Also record dimensions that appear on multiple arrays even if specialized
    # out of C params, so mismatched array shapes are always rejected.
    size_checks: dict[str, tuple[tuple[str, int], ...]] = {
        d: tuple(occ) for d, occ in all_size_occ.items() if len(occ) >= 2
    }
    size_expr_refs: dict[str, tuple[tuple[str, int, str], ...]] = {
        sym: tuple(refs) for sym, refs in size_expr_refs_mut.items()
    }

    # Promoted body-local temporaries (_off_the_stack adds them as pointer C args).
    heap_temps: dict[str, tuple[tuple[Any, ...], Any]] = {}
    for tname, ttype in getattr(sched.term, "temporaries", ()) or ():
        if tname in c_param_names and tname not in term_param_set:
            axes = tuple(getattr(ttype, "axes", ()) or ())
            heap_temps[tname] = (axes, getattr(ttype, "dtype", None))

    return (
        size_sources,
        size_checks,
        tuple(affine_extents),
        size_expr_refs,
        offset_to_ragged,
        term_param_names,
        heap_temps,
        written_set,
    )


def _eval_axis_extent(axis_expr: Any, sizes: Mapping[str, int]) -> int:
    """Evaluate a symbolic temporary axis extent against *sizes*."""
    if isinstance(axis_expr, int):
        return int(axis_expr)
    name = getattr(axis_expr, "name", None)
    if isinstance(name, str) and name in sizes:
        return int(sizes[name])
    from loopty.ir.expr import eval_expr

    return int(eval_expr(axis_expr, dict(sizes)))


def _strides_compatible(
    arr: Any,
    stride_axes: Mapping[int, Any],
) -> bool:
    """Return ``True`` if *arr*'s memory layout can be passed zero-copy to C."""
    if arr.size == 0 or arr.flags.c_contiguous:
        return True
    itemsize = int(arr.itemsize)
    if itemsize <= 0:
        return False
    ndim = arr.ndim
    running = 1
    for ax in range(ndim - 1, -1, -1):
        byte_stride = int(arr.strides[ax])
        if byte_stride % itemsize != 0:
            return False
        elem_stride = byte_stride // itemsize
        st_dt = stride_axes.get(ax)
        if st_dt is not None:
            if elem_stride < 0 and st_dt.kind != "i":
                return False
        elif int(arr.shape[ax]) > 1 and elem_stride != running:
            return False
        running *= int(arr.shape[ax])
    return True


def _unwrap_host_array(val: Any) -> tuple[Any, Any | None]:
    """Unwrap a host array, :class:`~loopty.Rows`, or :class:`~loopty.Arr`.

    Returns ``(values_array, offsets_or_None)``.
    """
    from loopty.backends.compiled import Rows

    if isinstance(val, Rows):
        return val.values, val.offsets
    if hasattr(val, "is_ragged") and hasattr(val, "numpy"):
        if val.is_ragged:
            return val.numpy(), val.offsets
        return val.numpy(), None
    return val, None


# }}}


# {{{ BoundNativeCKernel


class BoundNativeCKernel:
    """Zero-overhead bound :class:`NativeCKernel` invocation over fixed buffers.

    Verifies live buffer addresses, shapes, strides, dtypes, and writeability
    (and any non-static value checks) before invoking the compiled C function
    pointer directly. Supports zero-copy same-layout buffer swaps via
    ``bound(rhs=new_rhs)`` and ``bound.replace(rhs=new_rhs)``.
    """

    __slots__ = (
        "_bound_kwargs",
        "_buffers",
        "_c_args",
        "_c_fn",
        "_fast_bound_call",
        "_keepalive",
        "_kernel",
        "_lib",
        "_plan_bound",
    )

    def __init__(
        self,
        kernel: NativeCKernel,
        c_args: tuple[Any, ...],
        buffers: list[tuple[Any, ...]],
        keepalive: tuple[Any, ...],
        plan_bound: Any = None,
        bound_kwargs: Mapping[str, Any] | None = None,
    ) -> None:
        self._kernel = kernel
        self._lib = kernel._lib
        self._c_fn = kernel._c_fn
        self._c_args = c_args
        self._buffers = [] if plan_bound is not None else buffers
        self._keepalive = keepalive
        self._plan_bound = plan_bound
        self._bound_kwargs = dict(bound_kwargs) if bound_kwargs is not None else None
        call_gate = getattr(kernel, "_call_gate", None)
        fast_allowed = (
            call_gate.fast_dispatch_allowed
            if call_gate is not None
            else (getattr(kernel, "_bounds_checker", None) is None)
        )
        self._fast_bound_call = (
            plan_bound._fast_bound_call
            if (
                plan_bound is not None
                and not plan_bound._has_value_checks
                and fast_allowed
            )
            else None
        )

    @property
    def name(self) -> str:
        return self._kernel.name

    @property
    def diagnostics(self) -> Any:
        return getattr(self._kernel, "diagnostics", None)

    def replace(self, **updates: Any) -> BoundNativeCKernel:
        """Return a new bound call with one or more same-layout buffers swapped."""
        if self._plan_bound is None:
            raise ValueError(
                f"{self.name}.bind.replace() is only supported for direct host buffers"
            )
        new_pb = self._plan_bound.replace(**updates)
        return BoundNativeCKernel(
            self._kernel,
            new_pb._c_args,
            [],
            new_pb._keepalive,
            plan_bound=new_pb,
            bound_kwargs=(
                {**self._bound_kwargs, **updates}
                if self._bound_kwargs is not None
                else None
            ),
        )

    def __call__(self, **overrides: Any) -> None:
        rec = getattr(self._kernel, "_record_telemetry", None)
        t0 = time.perf_counter() if rec is not None else 0.0
        call_gate = getattr(self._kernel, "_call_gate", None)
        if (
            call_gate is not None
            and call_gate.has_runtime_bounds_check
            and self._bound_kwargs is not None
        ):
            merged_kw = (
                {**self._bound_kwargs, **overrides} if overrides else self._bound_kwargs
            )
            supplied = self._kernel._supplied(merged_kw)
            from loopty.ir.contract import resolve_sizes

            sizes_map = resolve_sizes(self._kernel._term_params, supplied)
            call_gate.check_runtime_bounds(supplied, sizes_map)
        if not overrides:
            fast = self._fast_bound_call
            if fast is not None:
                if fast() == 0:
                    self._kernel.call_count += 1
                    if rec is not None:
                        rec.record((time.perf_counter() - t0) * 1000.0)
                    return
        if self._plan_bound is not None:
            self._plan_bound(**overrides)
            if rec is not None:
                rec.record((time.perf_counter() - t0) * 1000.0)
            return
        if overrides:
            raise TypeError(
                f"{self.name}.bind() cannot swap buffers on ragged/heap-temp bindings"
            )
        from loopty.backends.compiled import check_buffers

        check_buffers(self._buffers)
        self._c_fn(*self._c_args)
        self._kernel.call_count += 1
        if rec is not None:
            rec.record((time.perf_counter() - t0) * 1000.0)

    def __repr__(self) -> str:
        return f"<BoundNativeCKernel {self._kernel.name!r}>"


# }}}
