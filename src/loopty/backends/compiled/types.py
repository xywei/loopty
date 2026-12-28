"""Shared types, argument/event helpers, and config normalizers for compiled calls."""

from __future__ import annotations

import sys
from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np


def _pkg() -> Any:
    """Return the ``loopty.backends.compiled`` package module if loaded."""
    return sys.modules.get("loopty.backends.compiled")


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

