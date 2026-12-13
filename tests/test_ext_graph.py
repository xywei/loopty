"""Check CUDA graph ordering and error handling without a GPU."""

import weakref
from types import SimpleNamespace

import pytest
from benchmarks.kernels import runtime
from benchmarks.kernels.graph import capture


class _Error(RuntimeError):
    def __init__(self, status):
        self.status = status
        super().__init__(status)


@pytest.fixture
def gpu(monkeypatch):
    log = []
    state = SimpleNamespace(device=2, log=log, fail=None)

    class Stream:
        def __init__(self, *, non_blocking):
            assert non_blocking
            self.capturing = False

        def __enter__(self):
            self.prev = state.current
            state.current = self

        def __exit__(self, *exc):
            state.current = self.prev

        def record(self):
            log.append("record")
            return self

        def wait_event(self, event):
            assert event is state.caller
            log.append("wait")

        def synchronize(self):
            assert self is not state.caller and not self.capturing
            log.append("sync")

        def is_capturing(self):
            return self.capturing

        def begin_capture(self):
            log.append("begin")
            if state.fail == "begin":
                raise _Error(801)
            self.capturing = True

        def end_capture(self):
            assert self.capturing
            self.capturing = False
            log.append("end")
            if state.fail == "end":
                raise _Error(901)
            return SimpleNamespace(launch=lambda *, stream: log.append(stream))

    class Array:
        device = SimpleNamespace(id=2)

    state.out = Array()
    state.caller = state.current = Stream(non_blocking=True)
    cuda = SimpleNamespace(
        runtime=SimpleNamespace(
            getDevice=lambda: state.device, CUDARuntimeError=_Error
        ),
        get_current_stream=lambda: state.current,
        Stream=Stream,
    )
    monkeypatch.setattr(
        runtime, "_cupy", lambda: SimpleNamespace(cuda=cuda, ndarray=Array)
    )
    return state


def test_order_lifetime_and_replay_on_current_stream(gpu):
    def launch():
        assert gpu.current is not gpu.caller
        gpu.log.append("capture" if gpu.current.is_capturing() else "warm")

    binding = weakref.ref(launch)
    replay = capture(launch, out=gpu.out)
    del launch
    assert binding() is not None
    assert gpu.log == ["record", "wait", "warm", "sync", "begin", "capture", "end"]
    assert gpu.current is gpu.caller
    assert replay() is gpu.out
    gpu.current = object()
    assert replay() is gpu.out
    gpu.device = 3
    with pytest.raises(ValueError, match="device 2"):
        replay()
    assert gpu.log[7:] == [gpu.caller, gpu.current]


def test_validate_before_work(gpu):
    gpu.device = 1
    with pytest.raises(ValueError, match="device 1"):
        capture(lambda: None, out=gpu.out)
    gpu.device = 2
    gpu.current.capturing = True
    with pytest.raises(ValueError, match="nested"):
        capture(lambda: None, out=gpu.out)
    assert not gpu.log


@pytest.mark.parametrize("fail", ["begin", "end"])
def test_unsupported_capture_restores_stream(gpu, fail):
    gpu.fail = fail
    with pytest.raises(ValueError, match="capture unavailable"):
        capture(lambda: None, out=gpu.out)
    assert gpu.current is gpu.caller
    assert gpu.log.count("end") == (fail == "end")


@pytest.mark.parametrize("warm", [True, False])
def test_failed_launch_preserves_original_exception(gpu, warm):
    gpu.fail = "end"

    def launch():
        if warm or gpu.current.capturing:
            raise _Error(700)

    with pytest.raises(_Error, match="700"):
        capture(launch, out=gpu.out)
    assert gpu.current is gpu.caller
    assert gpu.log == ["record", "wait", "sync"] + ([] if warm else ["begin", "end"])
