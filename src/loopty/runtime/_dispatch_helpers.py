# SPDX-License-Identifier: MIT
"""Zero-array-retention helpers, unified ``CallPlan`` guard & ``BoundDispatchCall``."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

#: Canonical target names supported by ``DispatchBundle``.
SUPPORTED_DISPATCH_TARGETS: tuple[str, ...] = ("c", "opencl", "cuda", "wasm")


def _normalize_target(name: str) -> str:
    norm = str(name).strip().lower()
    if norm not in SUPPORTED_DISPATCH_TARGETS:
        raise ValueError(
            f"Unsupported DispatchBundle target {name!r}; expected one of "
            f"{SUPPORTED_DISPATCH_TARGETS!r}"
        )
    return norm


def _dtype_cache_token(value: Any) -> str | None:
    """Convert a dtype specifier to a pure immutable string token."""
    if value is None:
        return None
    import numpy as np

    if isinstance(value, np.dtype):
        return value.name
    if isinstance(value, type) and issubclass(value, np.generic):
        return np.dtype(value).name
    if value is float:
        return "float64"
    if value is complex:
        return "complex128"
    if value is int:
        return "int64"
    if value is bool:
        return "bool"
    if isinstance(value, str):
        return np.dtype(value).name
    sname = getattr(value, "name", None)
    return sname if isinstance(sname, str) else str(value)


def _freeze_const_value(val: Any) -> Any:
    """Convert a compile-time constant into a hashable primitive (never an array)."""
    if val is None or isinstance(val, (bool, int, float, str, bytes)):
        return val
    if hasattr(val, "item") and getattr(val, "ndim", -1) == 0:
        return _freeze_const_value(val.item())
    if isinstance(val, (tuple, list)):
        return tuple(_freeze_const_value(x) for x in val)
    if isinstance(val, Mapping):
        return tuple(sorted((str(k), _freeze_const_value(v)) for k, v in val.items()))
    if hasattr(val, "dtype") and hasattr(val, "shape"):
        raise TypeError(
            "DispatchBundle const_args must be hashable compile-time constants, "
            f"not runtime arrays ({type(val).__name__})"
        )
    hash(val)
    return val


def _queue_cache_token(queue: Any) -> str | None:
    """Build a zero-reference device identity token for an OpenCL queue/context."""
    if queue is None:
        return None
    dev = getattr(queue, "device", None)
    if dev is None:
        devs = getattr(queue, "devices", None)
        dev = devs[0] if devs else None
    if dev is not None:
        return (
            f"ocl:{id(queue)}:{getattr(dev, 'vendor', '')}:"
            f"{getattr(dev, 'name', '')}:{getattr(dev, 'version', '')}"
        )
    return f"queue:{type(queue).__name__}:{id(queue)}"


class _UnifiedTargetGuard:
    """Uniform ``CallPlan``-backed validation for targets lacking native ``CallPlan``.

    Validates parameter count/names, dtypes, ranks, symbolic shared extents,
    writability of written outputs, and exact written-buffer address overlap on
    every call while keeping **zero strong references to user arrays**.
    """

    __slots__ = (
        "_buffer_names",
        "_contract",
        "_layout_table",
        "_name",
        "_param_names",
        "_term_params",
        "_written_indices",
        "_written_names",
    )

    def __init__(
        self,
        name: str,
        *,
        term: Any = None,
        written_names: frozenset[str] = frozenset(),
        max_layout_entries: int = 64,
    ) -> None:
        from loopty.backends.call_plan import LayoutTable

        self._name = name
        self._layout_table = LayoutTable(max_entries=max_layout_entries)
        self._term_params: dict[str, Any] = {}
        self._param_names: tuple[str, ...] = ()
        self._buffer_names: tuple[str, ...] = ()
        self._written_names: frozenset[str] = frozenset(written_names)
        self._contract: Any = None

        if term is not None:
            from loopty.backends.device_contract import CallContract
            from loopty.ir.term import ArrType

            self._term_params = dict(term.params)
            self._param_names = tuple(term.param_names)
            self._buffer_names = tuple(
                pname for pname, ty in term.params if isinstance(ty, ArrType)
            )
            if not self._written_names:
                self._written_names = frozenset(
                    stmt.assignee.array for stmt in term.stmts
                )
            self._contract = CallContract(self._term_params, queue=None)

        self._written_indices = tuple(
            i for i, nm in enumerate(self._buffer_names) if nm in self._written_names
        )

    def validate(self, args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> None:
        """Run unified shape, dtype, writability, and address-overlap checks."""
        import numpy as np

        from loopty.backends.call_plan import (
            check_address_overlap,
            compute_byte_span_rel,
        )

        if not self._param_names:
            return
        if len(args) > len(self._param_names):
            raise TypeError(
                f"{self._name}() takes at most {len(self._param_names)} "
                f"positional argument(s), got {len(args)}"
            )
        bound: dict[str, Any] = {}
        for pname, val in zip(self._param_names, args, strict=False):
            bound[pname] = val
        for k, v in kwargs.items():
            if k in bound:
                raise TypeError(
                    f"{self._name}() got multiple values for argument {k!r}"
                )
            if k not in self._term_params:
                raise TypeError(
                    f"{self._name}() got unexpected keyword argument {k!r}; "
                    f"expected {list(self._param_names)!r}"
                )
            bound[k] = v

        if self._contract is not None:
            self._contract.check(self._term_params, bound, {}, self._written_names)

        buf_names: list[str] = []
        buf_arrays: list[Any] = []
        buf_spans: list[tuple[int, int, int]] = []
        written_idx: list[int] = []
        for pname in self._buffer_names:
            if pname not in bound:
                continue
            arr = bound[pname]
            if isinstance(arr, np.ndarray):
                if pname in self._written_names and not arr.flags["W"]:
                    raise ValueError(
                        f"{self._name}() output argument {pname!r} must be writable"
                    )
                if pname in self._written_names:
                    written_idx.append(len(buf_arrays))
                buf_names.append(pname)
                buf_arrays.append(arr)
                buf_spans.append(
                    compute_byte_span_rel(arr.shape, arr.strides, arr.itemsize)
                )

        if written_idx and len(buf_arrays) >= 2:
            check_address_overlap(
                tuple(buf_names),
                buf_arrays,
                tuple(buf_spans),
                tuple(written_idx),
            )


@dataclass
class _CompiledEntry:
    """One cached specialized target compilation (holds ZERO user arrays)."""

    target: str
    dtype_key: tuple[tuple[str, str], ...]
    const_key: tuple[tuple[str, Any], ...]
    compiled: Any
    const_param_names: frozenset[str]
    guard: _UnifiedTargetGuard | None
    has_native_call_plan: bool
    used_fallback: bool = False


class BoundDispatchCall:
    """Reusable bound-call handle with zero-allocation fast-path.

    Holds bound user buffers **only on this instance** (never inside the parent
    :class:`DispatchBundle`), so deleting this handle releases all strong
    references to user arrays immediately.
    """

    __slots__ = (
        "_bound_args",
        "_bound_kwargs",
        "_bound_layouts",
        "_call_count",
        "_entry",
        "_native_bound",
        "_param_names",
    )

    def __init__(
        self,
        entry: _CompiledEntry,
        *,
        native_bound: Any = None,
        bound_args: tuple[Any, ...] = (),
        bound_kwargs: Mapping[str, Any] | None = None,
        param_names: tuple[str, ...] = (),
    ) -> None:
        self._entry = entry
        self._native_bound = native_bound
        self._bound_args = tuple(bound_args)
        self._bound_kwargs = dict(bound_kwargs) if bound_kwargs else {}
        self._param_names = tuple(param_names)
        self._call_count = 0

        self._bound_layouts: dict[str, Any] = {}
        if native_bound is None:
            import numpy as np

            from loopty.backends.call_plan import array_layout_key

            for idx, val in enumerate(self._bound_args):
                if isinstance(val, np.ndarray) and idx < len(self._param_names):
                    self._bound_layouts[self._param_names[idx]] = array_layout_key(val)
            for k, val in self._bound_kwargs.items():
                if isinstance(val, np.ndarray):
                    self._bound_layouts[k] = array_layout_key(val)

    @property
    def target(self) -> str:
        return self._entry.target

    @property
    def dtype(self) -> tuple[tuple[str, str], ...]:
        return self._entry.dtype_key

    @property
    def const_args(self) -> tuple[tuple[str, Any], ...]:
        return self._entry.const_key

    @property
    def call_count(self) -> int:
        return self._call_count

    @property
    def uses_native_bound_call_plan(self) -> bool:
        return self._native_bound is not None

    def replace(self, **overrides: Any) -> BoundDispatchCall:
        """Return a new :class:`BoundDispatchCall` with replaced same-layout buffers."""
        if not overrides:
            return self
        if self._native_bound is not None and hasattr(self._native_bound, "replace"):
            return BoundDispatchCall(
                self._entry,
                native_bound=self._native_bound.replace(**overrides),
                param_names=self._param_names,
            )
        new_args, new_kwargs = self._apply_overrides(overrides)
        if self._entry.guard is not None:
            self._entry.guard.validate(new_args, new_kwargs)
        return BoundDispatchCall(
            self._entry,
            bound_args=new_args,
            bound_kwargs=new_kwargs,
            param_names=self._param_names,
        )

    def _apply_overrides(
        self, overrides: Mapping[str, Any]
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        import numpy as np

        from loopty.backends.call_plan import array_layout_key

        args_list = list(self._bound_args)
        kwargs_copy = dict(self._bound_kwargs)
        name_to_pos = {nm: i for i, nm in enumerate(self._param_names)}

        for nm, val in overrides.items():
            expected_layout = self._bound_layouts.get(nm)
            if expected_layout is not None:
                if not isinstance(val, np.ndarray):
                    raise TypeError(
                        f"BoundDispatchCall replacement {nm!r} must be a numpy.ndarray"
                    )
                if array_layout_key(val) != expected_layout:
                    raise ValueError(
                        f"BoundDispatchCall replacement buffer {nm!r} layout mismatch"
                    )
            if nm in name_to_pos and name_to_pos[nm] < len(args_list):
                args_list[name_to_pos[nm]] = val
            else:
                kwargs_copy[nm] = val
        return tuple(args_list), kwargs_copy

    def __call__(self, **overrides: Any) -> Any:
        if self._native_bound is not None:
            res = self._native_bound(**overrides) if overrides else self._native_bound()
            self._call_count += 1
            return res

        if not overrides:
            res = self._entry.compiled(*self._bound_args, **self._bound_kwargs)
            self._call_count += 1
            return res

        eff_args, eff_kwargs = self._apply_overrides(overrides)
        if self._entry.guard is not None:
            self._entry.guard.validate(eff_args, eff_kwargs)
        res = self._entry.compiled(*eff_args, **eff_kwargs)
        self._call_count += 1
        return res

    def __repr__(self) -> str:
        return (
            f"BoundDispatchCall(target={self.target!r}, "
            f"native_fast_path={self.uses_native_bound_call_plan!r}, "
            f"calls={self._call_count})"
        )
