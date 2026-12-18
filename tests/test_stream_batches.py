"""Tests for ``loopty.stream_batches`` and ``loopty.DoubleBufferedStream``."""

from __future__ import annotations

import numpy as np
import pytest

from loopty import (
    Arr,
    DoubleBufferedStream,
    Fin,
    Real,
    Schedule,
    kernel,
    stream_batches,
)


def _opencl_queue():
    cl = pytest.importorskip("pyopencl")
    try:
        platforms = cl.get_platforms()
    except cl.LogicError:
        pytest.skip("no OpenCL platforms available")
    if not platforms:
        pytest.skip("no OpenCL platforms available")
    pocl = [p for p in platforms if "portable" in p.name.lower()]
    dev = (pocl[0] if pocl else platforms[0]).get_devices()[0]
    ctx = cl.Context([dev])
    return cl, ctx, cl.CommandQueue(ctx)


@kernel
def matmul_accum(
    A: Arr[Fin[M], Fin[K], Real],  # noqa: F821
    B: Arr[Fin[K], Fin[N], Real],  # noqa: F821
    out: Arr[Fin[M], Fin[N], Real],  # noqa: F821
):
    """Accumulate ``out += A @ B`` in float64."""
    for m, n in out.dom:
        for k in A.dom[m]:
            out[m, n] += A[m, k] * B[k, n]


@kernel
def weighted_matmul_accum(
    A: Arr[Fin[M], Fin[K], Real],  # noqa: F821
    B: Arr[Fin[K], Fin[N], Real],  # noqa: F821
    alpha: Real,
    out: Arr[Fin[M], Fin[N], Real],  # noqa: F821
):
    """Accumulate ``out += alpha * (A @ B)`` in float64."""
    for m, n in out.dom:
        for k in A.dom[m]:
            out[m, n] += alpha * A[m, k] * B[k, n]


# {{{ OpenCL PoCL differential parity tests


def test_stream_batches_empty_returns_marker_and_preserves_output() -> None:
    """0 batches returns a valid marker event and leaves output unchanged."""
    cl, _ctx, q = _opencl_queue()
    import pyopencl.array as cla

    sched = Schedule(matmul_accum, target="opencl").on_groups(matmul_accum.m)
    init = np.full((8, 6), 3.25, dtype=np.float64)
    A_d = cla.to_device(q, np.ones((8, 4), dtype=np.float64))
    out_d = cla.to_device(q, init.copy())

    ev = stream_batches(
        sched,
        q,
        [],
        fixed_kwargs={"A": A_d, "out": out_d},
    )
    assert isinstance(ev, cl.Event)
    ev.wait()
    np.testing.assert_array_equal(out_d.get(), init)


@pytest.mark.parametrize("n_batches", [1, 5, 7])
@pytest.mark.parametrize("slots", [1, 2, 3])
def test_stream_batches_accumulates_exact_parity_opencl(
    n_batches: int, slots: int
) -> None:
    """1, 5, and 7 batches accumulating ``out += A @ B_c`` match single-shot NumPy."""
    cl, _ctx, q = _opencl_queue()
    import pyopencl.array as cla

    rng = np.random.default_rng(100 + n_batches * 10 + slots)
    M, K, N = 19, 13, 11
    A = rng.normal(size=(M, K)).astype(np.float64)
    B_list = [rng.normal(size=(K, N)).astype(np.float64) for _ in range(n_batches)]
    init_out = rng.normal(size=(M, N)).astype(np.float64)

    A_d = cla.to_device(q, A)
    out_d = cla.to_device(q, init_out.copy())

    sched = Schedule(matmul_accum, target="opencl").on_groups(matmul_accum.m)
    ev = stream_batches(
        sched,
        q,
        [{"B": b} for b in B_list],
        fixed_kwargs={"A": A_d, "out": out_d},
        slots=slots,
    )
    assert isinstance(ev, cl.Event)
    ev.wait()

    expected = init_out + sum(A @ b for b in B_list)
    got = out_d.get()
    max_err = float(np.max(np.abs(got - expected)))
    assert max_err < 1e-13, f"max_err={max_err}"


def test_stream_batches_compiled_and_pinned_opencl() -> None:
    """Supports pre-compiled ``Compiled`` runners and ``pinned=True`` staging."""
    cl, _ctx, q = _opencl_queue()
    import pyopencl.array as cla

    rng = np.random.default_rng(42)
    M, K, N = 16, 12, 10
    A = rng.normal(size=(M, K)).astype(np.float64)
    B_list = [rng.normal(size=(K, N)).astype(np.float64) for _ in range(6)]

    sched = Schedule(matmul_accum, target="opencl").on_groups(matmul_accum.m)
    compiled = sched.compiled(q)

    A_d = cla.to_device(q, A)
    out_d = cla.to_device(q, np.zeros((M, N), dtype=np.float64))

    ev = stream_batches(
        compiled,
        q,
        [{"B": b} for b in B_list],
        fixed_kwargs={"A": A_d, "out": out_d},
        slots=2,
        pinned=True,
    )
    assert isinstance(ev, cl.Event)
    ev.wait()

    expected = sum(A @ b for b in B_list)
    max_err = float(np.max(np.abs(out_d.get() - expected)))
    assert max_err < 1e-13, f"max_err={max_err}"


def test_stream_batches_heterogeneous_variable_shapes_reuses_max_buffers() -> None:
    """Variable-shape batch payloads reuse max-sized ping-pong buffers cleanly."""
    _cl, _ctx, q = _opencl_queue()
    import pyopencl.array as cla

    rng = np.random.default_rng(7)
    M, N = 14, 9
    k_sizes = [3, 17, 5, 29, 1, 11]
    A_list = [rng.normal(size=(M, k)).astype(np.float64) for k in k_sizes]
    B_list = [rng.normal(size=(k, N)).astype(np.float64) for k in k_sizes]

    sched = Schedule(matmul_accum, target="opencl").on_groups(matmul_accum.m)
    stream = DoubleBufferedStream(sched, q, slots=2)

    out_d = cla.to_device(q, np.zeros((M, N), dtype=np.float64))
    ev = stream.run(
        [{"A": a, "B": b} for a, b in zip(A_list, B_list, strict=True)],
        fixed_kwargs={"out": out_d},
    )
    ev.wait()

    assert stream.allocated_bytes == {
        "A": M * max(k_sizes) * 8,
        "B": max(k_sizes) * N * 8,
    }
    expected = sum(a @ b for a, b in zip(A_list, B_list, strict=True))
    max_err = float(np.max(np.abs(out_d.get() - expected)))
    assert max_err < 1e-13, f"max_err={max_err}"

    # Second run with smaller shapes reuses the existing buffers without shrinking.
    small_a = rng.normal(size=(M, 4)).astype(np.float64)
    small_b = rng.normal(size=(4, N)).astype(np.float64)
    buf_ids_before = {
        k: [id(buf) for buf in bufs] for k, bufs in stream._slot_buffers.items()
    }
    stream.run([{"A": small_a, "B": small_b}], fixed_kwargs={"out": out_d}).wait()
    buf_ids_after = {
        k: [id(buf) for buf in bufs] for k, bufs in stream._slot_buffers.items()
    }
    assert buf_ids_before == buf_ids_after
    max_err2 = float(np.max(np.abs(out_d.get() - (expected + small_a @ small_b))))
    assert max_err2 < 1e-13, f"max_err2={max_err2}"


def test_stream_batches_step_kwargs_callable_and_sequence() -> None:
    """Supports per-step extra kwargs as a callable or sequence (e.g. scalars)."""
    _cl, _ctx, q = _opencl_queue()
    import pyopencl.array as cla

    rng = np.random.default_rng(19)
    M, K, N = 10, 7, 8
    A = rng.normal(size=(M, K)).astype(np.float64)
    B_list = [rng.normal(size=(K, N)).astype(np.float64) for _ in range(5)]
    alphas = [0.5, -1.25, 2.0, 0.75, -0.5]
    expected = sum(alpha * (A @ b) for alpha, b in zip(alphas, B_list, strict=True))

    sched = Schedule(weighted_matmul_accum, target="opencl").on_groups(
        weighted_matmul_accum.m
    )
    A_d = cla.to_device(q, A)

    # 1. Sequence of dicts
    out1 = cla.to_device(q, np.zeros((M, N), dtype=np.float64))
    stream_batches(
        sched,
        q,
        [{"B": b} for b in B_list],
        fixed_kwargs={"A": A_d, "out": out1},
        step_kwargs=[{"alpha": np.float64(a)} for a in alphas],
        slots=2,
    ).wait()
    assert float(np.max(np.abs(out1.get() - expected))) < 1e-13

    # 2. Callable step_kwargs(c)
    out2 = cla.to_device(q, np.zeros((M, N), dtype=np.float64))
    stream_batches(
        sched,
        q,
        [{"B": b} for b in B_list],
        fixed_kwargs={"A": A_d, "out": out2},
        step_kwargs=lambda c: {"alpha": np.float64(alphas[c])},
        slots=2,
    ).wait()
    assert float(np.max(np.abs(out2.get() - expected))) < 1e-13


def test_cpu_device_does_not_create_extra_transfer_queue() -> None:
    """On CPU OpenCL devices or slots=1, transfer_queue reuses queue directly."""
    cl, _ctx, q = _opencl_queue()
    sched = Schedule(matmul_accum, target="opencl").on_groups(matmul_accum.m)

    s1 = DoubleBufferedStream(sched, q, slots=1)
    assert s1.transfer_queue is q

    if not (q.device.type & cl.device_type.GPU):
        s2 = DoubleBufferedStream(sched, q, slots=2)
        assert s2.transfer_queue is q


# }}}


# {{{ Exact OpenCL event-chaining order verification (unit tests)


class _FakeDevice:
    def __init__(self, dev_type: int) -> None:
        self.type = dev_type


class _FakeContext:
    pass


class _FakeQueue:
    def __init__(self, context: _FakeContext, device: _FakeDevice, name: str) -> None:
        self.context = context
        self.device = device
        self.name = name
        self.flushes = 0

    def flush(self) -> None:
        self.flushes += 1


class _FakeEvent:
    def __init__(self, label: str) -> None:
        self.label = label

    def __repr__(self) -> str:
        return f"Event({self.label!r})"


class _FakeBuffer:
    def __init__(self, name: str, slot: int, size: int) -> None:
        self.name = name
        self.slot = slot
        self.size = size


class _FakeDeviceView:
    def __init__(self, buf: _FakeBuffer, shape: tuple[int, ...], dtype: np.dtype):
        self.buf = buf
        self.shape = shape
        self.dtype = dtype


class _RecordingStream(DoubleBufferedStream):
    """Subclass overriding OpenCL buffer/copy calls to trace exact event DAG."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.h2d_log: list[dict] = []
        self.marker_log: list[list] = []

    def _ensure_slots(self, max_bytes_by_arg) -> None:
        for arg_name, needed in max_bytes_by_arg.items():
            alloc_bytes = max(1, int(needed))
            if self._slot_nbytes.get(arg_name, 0) >= alloc_bytes:
                continue
            self._slot_buffers[arg_name] = [
                _FakeBuffer(arg_name, s, alloc_bytes) for s in range(self._slots)
            ]
            self._slot_nbytes[arg_name] = alloc_bytes

    def _make_device_view(self, slot_buf, shape, dtype):
        return _FakeDeviceView(slot_buf, shape, dtype)

    def _enqueue_h2d(self, arg_name, slot_idx, host_arr, wait_for, prev_slot_h2d):
        ev = _FakeEvent(f"h2d_{len(self.h2d_log)}_{arg_name}_s{slot_idx}")
        self.h2d_log.append(
            {
                "arg": arg_name,
                "slot": slot_idx,
                "buf": self._slot_buffers[arg_name][slot_idx],
                "nbytes": host_arr.nbytes,
                "wait_for": list(wait_for),
                "event": ev,
            }
        )
        return ev

    def _enqueue_marker(self, wait_for):
        ev = _FakeEvent("marker")
        self.marker_log.append(list(wait_for))
        return ev


class _RecordingRunner:
    def __init__(self) -> None:
        self.launch_log: list[dict] = []

    def launch(self, queue, *, wait_for=None, **kwargs):
        step = len(self.launch_log)
        ev = _FakeEvent(f"compute_{step}")
        self.launch_log.append(
            {
                "step": step,
                "queue": queue,
                "wait_for": list(wait_for) if wait_for else [],
                "kwargs": dict(kwargs),
                "event": ev,
            }
        )
        return ev


@pytest.mark.parametrize("slots", [1, 2, 3])
def test_event_chaining_slot_reuse_and_compute_order(slots: int) -> None:
    """Verify exact DAG:
    - H2D[c] into slot s = c % slots waits on compute[c - slots] (for c >= slots)
    - compute[c] waits on [h2d[c], compute[c - 1]]
    - Final returned event is compute[C - 1]
    """
    ctx = _FakeContext()
    gpu = _FakeDevice(dev_type=4)  # CL_DEVICE_TYPE_GPU
    q_compute = _FakeQueue(ctx, gpu, "compute")
    q_transfer = _FakeQueue(ctx, gpu, "transfer")
    runner = _RecordingRunner()

    stream = _RecordingStream(
        runner, q_compute, transfer_queue=q_transfer, slots=slots
    )
    init_ev = _FakeEvent("init")
    n_steps = 6
    batches = [
        {"T": np.arange((c + 1) * 4, dtype=np.float64)} for c in range(n_steps)
    ]

    final_ev = stream.run(
        batches,
        fixed_kwargs={"out": "shared_out"},
        step_kwargs=lambda c: {"step_id": c},
        wait_for=[init_ev],
    )

    assert len(stream.h2d_log) == n_steps
    assert len(runner.launch_log) == n_steps
    assert final_ev is runner.launch_log[-1]["event"]
    assert stream.last_event is final_ev
    # Both queues flushed on each step for GPU overlap.
    assert q_transfer.flushes == n_steps
    assert q_compute.flushes == n_steps

    for c in range(n_steps):
        h2d = stream.h2d_log[c]
        comp = runner.launch_log[c]
        expected_slot = c % slots
        assert h2d["slot"] == expected_slot
        assert comp["kwargs"]["T"].buf is stream._slot_buffers["T"][expected_slot]
        assert comp["kwargs"]["out"] == "shared_out"
        assert comp["kwargs"]["step_id"] == c

        # H2D[c] dependency check:
        if c < slots:
            assert h2d["wait_for"] == [init_ev]
        else:
            prev_slot_compute = runner.launch_log[c - slots]["event"]
            assert h2d["wait_for"] == [prev_slot_compute]

        # Compute[c] dependency check:
        if c == 0:
            assert comp["wait_for"] == [h2d["event"], init_ev]
        else:
            prev_compute = runner.launch_log[c - 1]["event"]
            assert comp["wait_for"] == [h2d["event"], prev_compute]


def test_empty_batches_marker_forwards_wait_for() -> None:
    ctx = _FakeContext()
    q = _FakeQueue(ctx, _FakeDevice(2), "cpu")
    runner = _RecordingRunner()
    stream = _RecordingStream(runner, q, slots=2)
    init_ev = _FakeEvent("upstream")

    ev = stream.run([], wait_for=init_ev)
    assert ev.label == "marker"
    assert stream.marker_log == [[init_ev]]
    assert runner.launch_log == []


def test_stream_validation_errors() -> None:
    ctx1 = _FakeContext()
    ctx2 = _FakeContext()
    q1 = _FakeQueue(ctx1, _FakeDevice(2), "q1")
    q2 = _FakeQueue(ctx2, _FakeDevice(2), "q2")
    runner = _RecordingRunner()

    with pytest.raises(ValueError, match="slots must be a positive integer"):
        DoubleBufferedStream(runner, q1, slots=0)
    with pytest.raises(ValueError, match="slots must be a positive integer"):
        DoubleBufferedStream(runner, q1, slots=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="same OpenCL context"):
        DoubleBufferedStream(runner, q1, transfer_queue=q2)

    stream = _RecordingStream(runner, q1, slots=2)
    with pytest.raises(ValueError, match="step_kwargs length"):
        stream.run([{"T": np.zeros(4)}], step_kwargs=[{}, {}])
    with pytest.raises(ValueError, match="provided in both batches and step_kwargs"):
        stream.run([{"T": np.zeros(4)}], step_kwargs=[{"T": 1}])


# }}}
