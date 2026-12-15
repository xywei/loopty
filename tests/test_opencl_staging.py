"""Model deferred copies without a driver. Also exercise real OpenCL on request."""

import os
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
from examples.steps import step_53

from loopty.stdlib.staging import Pipeline


@pytest.fixture
def simulated(monkeypatch):
    """Queue work until a wait. Log which transfers can be outstanding together."""
    log = []
    queues = []

    class Queue:
        properties = 0

        def __init__(self, context, device):
            self.context = context
            self.device = device
            self.index = len(queues)
            queues.append(self)
            self.pending = []

        def flush(self):
            log.append(("flush", self.index))

        def finish(self):
            while self.pending:
                self.pending.pop(0)()

        def enqueue(self, task):
            self.pending.append(task)
            return SimpleNamespace(wait=self.finish)

    class Buffer:
        def __init__(self, x):
            self.array = x
            self.data = self

        def __getitem__(self, key):
            return self.array[key]

    def alloc(q, shape, dtype):
        log.append(("allocate", q.index))
        return Buffer(np.empty(shape, dtype))

    def fixed(q, array):
        log.append(("fixed", q.index))
        return array.copy()

    def copy(q, dst, src, *, is_blocking):
        assert not is_blocking

        def finish():
            log.append(("complete", q.index))
            if isinstance(dst, Buffer):
                dst.array[: len(src)] = src
            else:
                dst[:] = src.array[: len(dst)]

        return q.enqueue(finish)

    class Compiled:
        dtypes = dict.fromkeys(("samples", "weights", "out"), np.dtype("float64"))

        def __init__(self, q):
            self.q = q

        def __call__(self, samples, weights, out):
            if len(samples) == 1:
                raise ValueError("simulated tail rejection")

            def run():
                out[:] = samples @ weights

            self.last_event = self.q.enqueue(run)

    schedule = SimpleNamespace(
        target="opencl",
        kernel=SimpleNamespace(
            default_entrypoint=SimpleNamespace(
                get_read_variables=lambda: {"samples", "weights"}
            )
        ),
        lowering=SimpleNamespace(results=("out",)),
        compiled=Compiled,
    )
    cl = ModuleType("pyopencl")
    cl.array = ModuleType("pyopencl.array")
    cl.CommandQueue = Queue
    cl.enqueue_copy = copy
    cl.command_queue_properties = SimpleNamespace(OUT_OF_ORDER_EXEC_MODE_ENABLE=1)
    cl.array.empty = alloc
    cl.array.to_device = fixed
    monkeypatch.setitem(sys.modules, "pyopencl", cl)
    monkeypatch.setitem(sys.modules, "pyopencl.array", cl.array)
    q = Queue("ctx", "chip")

    def make(**kw):
        args = dict(
            rows=4,
            slots=2,
            fixed={"weights": np.arange(3.0)},
            outputs={"out": ((), np.float64)},
        )
        return Pipeline(schedule, q, **(args | kw))

    return make, log, queues


def test_overlapping_reuse(simulated):
    make, log, _ = simulated
    pipe = make()
    for n in (14, 12, 6):
        samples = np.arange(n * 3, dtype=float).reshape(n, 3)
        np.testing.assert_array_equal(
            pipe(samples=samples)["out"], samples @ np.arange(3.0)
        )
    assert log.count(("fixed", 0)) == 1
    assert [i for tag, i in log if tag == "allocate"] == [0, 0, 1, 1]
    assert log.index(("flush", 1)) < log.index(("complete", 0))


def test_resident_lifetime(simulated):
    make, _, queues = simulated
    pipe = make()
    x = np.arange(6.0).reshape(2, 3)
    with pytest.raises(ValueError, match="upload"):
        pipe.launch()
    pipe.upload(samples=x)
    x[:] = 0
    with pytest.raises(ValueError, match="launch"):
        pipe.download()
    pipe.launch()
    pipe.launch().wait()
    np.testing.assert_array_equal(pipe.download()["out"], [5, 14])
    with pytest.raises(ValueError, match="tail rejection"):
        pipe(samples=np.ones((5, 3)))
    assert all(not q.pending for q in queues)
    with pytest.raises(ValueError, match="upload"):
        pipe.launch()
    with pytest.raises(ValueError, match="capacity"):
        pipe.upload(samples=np.ones((8, 3)))
    with pytest.raises(ValueError, match="shape"):
        pipe(samples=np.ones((3, 4)))


def test_layout_checks(simulated):
    make, _, queues = simulated
    with pytest.raises(ValueError, match="positive"):
        make(slots=0)
    with pytest.raises(ValueError, match="read-only"):
        make(fixed={"out": np.ones(4)})
    pipe = make()
    with pytest.raises(ValueError, match="dtype"):
        pipe(samples=np.ones(3, dtype=np.float32))
    with pytest.raises(ValueError, match="contiguous"):
        pipe(samples=np.ones((3, 4)).T)
    queues[0].properties = 1
    with pytest.raises(ValueError, match="in-order"):
        make()


def test_csv(tmp_path):
    file = tmp_path / "depth.csv"
    file.write_text("depth_mm\n0\n1.5\n")
    x = step_53.column(file, "depth_mm")
    with pytest.raises(ValueError, match="column"):
        step_53.column(file, "rate_per_mm")
    rates = np.ones(16)
    with pytest.raises(ValueError, match="nonnegative"):
        step_53.validate(-x, rates)
    with pytest.raises(ValueError, match="16 rates"):
        step_53.validate(x, rates[:15])
    result, _ = step_53.experiment(x, rates)
    np.testing.assert_allclose(result, np.exp(-x))


@pytest.mark.skipif(not os.environ.get("PYOPENCL_CTX"), reason="select an FP64 device")
def test_opencl_uneven_batches():
    cl = pytest.importorskip("pyopencl")
    queue = cl.CommandQueue(cl.create_some_context(interactive=False))
    if not queue.device.double_fp_config or queue.device.max_work_group_size < 64:
        pytest.skip("requires FP64 and groups of 64")
    rates = np.arange(1, 17) / 16
    pipe = step_53.staged(queue, rates, 9, 2)
    x = np.linspace(0.0, 1.0, 37)
    np.testing.assert_allclose(pipe(depth=x)["out"], step_53.reference(x, rates))
    pipe.upload(depth=x[:4])
    pipe.launch().wait()
    np.testing.assert_allclose(pipe.download()["out"], step_53.reference(x[:4], rates))
