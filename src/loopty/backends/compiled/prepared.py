"""Prepared host calls and direct ctypes ABI bindings."""

from __future__ import annotations

from ctypes import addressof, c_char
from typing import Any

import numpy as np

from loopty.backends.compiled.types import _pkg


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
        pkg = _pkg()
        checker = getattr(pkg, "check_buffers", check_buffers)
        checker(self.buffers)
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

    def replace(self, **updates: Any) -> Prepared:
        """Return a new :class:`Prepared` call with same-layout host arrays swapped.

        Verifies identical shape, strides, dtype (including byte order),
        writeability, and contiguity without copying, and re-runs address
        overlap checks against all written outputs.
        """
        if not updates:
            return self
        from loopty.backends.call_plan import (
            array_layout_key,
            check_address_overlap,
            compute_byte_span_rel,
        )

        new_call = dict(self._call)
        new_results = dict(self.results)
        for nm, arr in updates.items():
            if nm not in new_call or not isinstance(new_call[nm], np.ndarray):
                raise TypeError(
                    f"{self._name}.prepare.replace() got unknown buffer {nm!r}"
                )
            old_arr = new_call[nm]
            old_key = array_layout_key(old_arr)
            new_key = array_layout_key(arr)
            if old_key != new_key:
                raise ValueError(
                    f"{self._name}.prepare.replace(): replacement for {nm!r} has "
                    f"layout {new_key}, expected {old_key}"
                )
            new_call[nm] = arr
            if nm in new_results:
                new_results[nm] = arr

        buf_names = [nm for nm, v in new_call.items() if isinstance(v, np.ndarray)]
        buf_arrs = [new_call[nm] for nm in buf_names]
        buf_spans = [
            compute_byte_span_rel(a.shape, a.strides, a.itemsize) for a in buf_arrs
        ]
        written_idx = [i for i, nm in enumerate(buf_names) if nm in new_results]
        check_address_overlap(buf_names, buf_arrs, buf_spans, written_idx)

        replaced = Prepared(
            self._name,
            self._executor,
            new_call,
            self._flags,
            self._checks,
            (),
            new_results,
            self._context,
        )
        replaced._heap = self._heap
        replaced._plain = self._plain
        replaced._layout_only = self._layout_only
        replaced._bound = _bind_host(self._executor, new_call)
        return replaced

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
