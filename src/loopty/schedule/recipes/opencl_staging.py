"""Reusable OpenCL storage for independent, dense row batches."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import ExitStack

import numpy as np

from loopty import Schedule
from loopty.schedule.recipes._common import check_ints


def _layout(array):
    if (
        not isinstance(array, np.ndarray)
        or not array.ndim
        or not array.size
        or not array.flags.c_contiguous
        or array.dtype.kind not in "biufc"
        or not array.dtype.isnative
    ):
        raise ValueError("expected nonempty contiguous native numeric arrays")
    return array.shape[1:], array.dtype


class _Slot:
    """A private in-order queue and storage. Copies retain host memory."""

    def __init__(self, schedule, queue):
        self.call = schedule.compiled(queue)
        self.queue = queue
        self.buffers, self.events = {}, []

    def allocate(self, rows, layout):
        import pyopencl.array as ca

        self.buffers = {
            name: ca.empty(self.queue, (rows, *shape), dtype)
            for name, (shape, dtype) in layout.items()
        }

    def copy(self, host, *, upload):
        import pyopencl as cl

        for name, x in host.items():
            dst, src = (
                (self.buffers[name].data, x) if upload else (x, self.buffers[name].data)
            )
            self.events.append(
                cl.enqueue_copy(self.queue, dst, src, is_blocking=False)
            )

    def launch(self, n, fixed):
        self.call(**fixed, **{name: a[:n] for name, a in self.buffers.items()})
        return self.call.last_event

    def wait(self):
        events, self.events = self.events, []
        try:
            for event in events:
                event.wait()
        except BaseException:
            self.queue.finish()
            raise


class Pipeline:
    """Reuse one set of OpenCL buffers per slot, sharing fixed read-only tables."""

    def __init__(
        self,
        schedule: Schedule,
        queue,
        *,
        rows: int,
        outputs: Mapping[str, tuple[tuple[int, ...], object]],
        fixed: Mapping[str, np.ndarray] | None = None,
        slots: int = 1,
    ):
        check_ints((rows, slots), "expected positive rows and slots")
        if schedule.target != "opencl":
            raise ValueError("expected an OpenCL schedule")
        if not outputs or set(outputs) != set(schedule.lowering.results):
            raise ValueError("name exactly the schedule outputs")
        if outputs.keys() & schedule.kernel.default_entrypoint.get_read_variables():
            raise ValueError("expected write-only outputs")
        tables = dict(fixed or {})
        if tables.keys() & outputs.keys():
            raise ValueError("fixed arrays must be read-only")
        for array in tables.values():
            _layout(array)
        self._outputs = {}
        for name, (shape, dtype) in outputs.items():
            if not isinstance(shape, tuple):
                raise ValueError("expected a tuple of positive output dimensions")
            check_ints(
                shape, "expected a tuple of positive output dimensions", nonempty=False
            )
            self._outputs[name] = (shape, np.dtype(dtype))

        import pyopencl as cl
        import pyopencl.array as ca

        if queue.properties & cl.command_queue_properties.OUT_OF_ORDER_EXEC_MODE_ENABLE:
            raise ValueError("expected an in-order OpenCL queue")
        self._slots = [_Slot(schedule, queue)]
        dtypes = self._slots[0].call.dtypes
        if any(dtypes.get(k) != a.dtype for k, a in tables.items()) or any(
            dtypes.get(k) != dtype for k, (_, dtype) in self._outputs.items()
        ):
            raise ValueError("expected fixed arrays and outputs matching the schedule")
        self._inputs = dtypes.keys() - self._outputs.keys() - tables.keys()
        if not self._inputs:
            raise ValueError("expected at least one varying input")
        self._slots.extend(
            _Slot(schedule, cl.CommandQueue(queue.context, device=queue.device))
            for _ in range(slots - 1)
        )
        self._fixed = {k: ca.to_device(queue, a) for k, a in tables.items()}
        self._rows = rows
        self._layout = self._resident = None
        self._ready = False

    def _prepare(self, inputs, *, resident=False):
        if inputs.keys() != self._inputs:
            raise ValueError(f"expected inputs {sorted(self._inputs)}")
        layout = {k: _layout(a) for k, a in inputs.items()}
        counts = {len(a) for a in inputs.values()}
        if len(counts) != 1:
            raise ValueError("expected the same row count for every input")
        n = counts.pop()
        if resident and n > self._rows:
            raise ValueError("resident input exceeds slot capacity")
        if self._layout is None:
            dtypes = self._slots[0].call.dtypes
            if any(dtypes[k] != dtype for k, (_, dtype) in layout.items()):
                raise ValueError("input dtype differs from schedule")
            for slot in self._slots:
                slot.allocate(self._rows, layout | self._outputs)
            self._layout = layout
        elif self._layout != layout:
            raise ValueError("input row shape or dtype changed")
        self._resident, self._ready = None, False
        return n

    def _host(self, n):
        return {
            k: np.empty((n, *shape), dtype)
            for k, (shape, dtype) in self._outputs.items()
        }

    def __call__(self, /, **inputs):
        """Stage successive row slices and gather into disjoint host slices."""
        n = self._prepare(inputs)
        out = self._host(n)
        with ExitStack() as pending:
            for slot in self._slots:
                pending.callback(slot.wait)
            for i, start in enumerate(range(0, n, self._rows)):
                slot = self._slots[i % len(self._slots)]
                slot.wait()
                stop = min(start + self._rows, n)
                slot.copy({k: a[start:stop] for k, a in inputs.items()}, upload=True)
                slot.events.append(slot.launch(stop - start, self._fixed))
                slot.copy({k: a[start:stop] for k, a in out.items()}, upload=False)
                slot.queue.flush()
        return out

    def upload(self, /, **inputs):
        """Replace the resident input. The caller can reuse host memory on return."""
        n = self._prepare(inputs, resident=True)
        slot = self._slots[0]
        try:
            slot.copy(inputs, upload=True)
        finally:
            slot.wait()
        self._resident = n

    def launch(self):
        """Enqueue the resident computation and return its completion event."""
        if self._resident is None:
            raise ValueError("upload a resident batch before launching")
        self._ready = False
        event = self._slots[0].launch(self._resident, self._fixed)
        self._ready = True
        return event

    def download(self):
        """Return a completed host snapshot of the latest resident output."""
        if not self._ready:
            raise ValueError("launch a resident computation before downloading")
        slot, out = self._slots[0], self._host(self._resident)
        try:
            slot.copy(out, upload=False)
        finally:
            slot.wait()
        return out
