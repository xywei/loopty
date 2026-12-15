"""Independent payload limits and deterministic restart from a local array."""

import numpy as np
import pytest
from benchmarks.fixtures import audio_chunks, checkpoint

from loopty.stdlib.checkpoints import Checkpoint
from loopty.stdlib.resources import ByteBudget, chunks


def test_nested_slices_are_global_and_lazy():
    read = ByteBudget("read", 64, 8, reserved=8)
    copies = ByteBudget("worker", 48, 16)
    packet = ByteBudget("link", 32, 8)
    assert next(chunks(10**30, read)) == slice(0, 7)
    slots = [
        (part.start, part.stop)
        for window in chunks(17, read)
        for part in chunks(window, packet, copies)
    ]
    assert slots == [(0, 3), (3, 6), (6, 7), (7, 10), (10, 13), (13, 14), (14, 17)]
    assert list(chunks(0, ByteBudget("unused", 0, 4))) == []


def test_no_memory_or_malformed_budget():
    with pytest.raises(ValueError, match="worker"):
        list(chunks(1, ByteBudget("worker", 7, 8)))
    for args in [(0, 0, 0), (10, 1, 11), (True, 1, 0), (1, 1, -1)]:
        with pytest.raises(ValueError):
            ByteBudget("host", *args)
    for bad in [-1, True, slice(None, 4), slice(4, 2), slice(0, 2, 2)]:
        with pytest.raises(ValueError):
            list(chunks(bad, audio_chunks.READ))
    with pytest.raises(ValueError):
        list(chunks(5))


def test_stream_little_endian_on_disk(tmp_path):
    source, dest = tmp_path / "raw", tmp_path / "output"
    sizes = []

    def work(data):
        sizes.append(len(data))
        assert data.dtype == np.float64
        return 2 * data

    samples = np.arange(17, dtype="<f8")
    samples.tofile(source)
    audio_chunks.stream(source, dest, work)
    np.testing.assert_array_equal(np.fromfile(dest, dtype="<f8"), samples * 2)
    assert sizes == [3, 3, 1, 3, 3, 1, 3]
    with pytest.raises(FileExistsError):
        audio_chunks.stream(source, source, work)
    source.write_bytes(b"short")
    with pytest.raises(ValueError, match="incomplete"):
        audio_chunks.stream(source, dest, work)


@pytest.mark.parametrize("dtype", [">f8", "int32", "complex128"])
def test_resume_strided_array_and_refuse_corruption(dtype, tmp_path):
    result = np.arange(12, dtype=dtype).reshape(4, 3).T
    saved = Checkpoint(tmp_path / "state", "sample")
    saved.save(3, result)
    n, state = saved.restore(like=result)
    assert n == 3 and state.dtype == result.dtype
    np.testing.assert_array_equal(state, result)
    with pytest.raises(ValueError, match="schema"):
        saved.restore(like=result.ravel())
    with pytest.raises(ValueError, match="key"):
        Checkpoint(saved.path, "other").restore(like=result)
    good = saved.path.read_bytes()
    for bad in [
        good + b"x",
        good[:-1],
        good[:7],
        good[:-1] + bytes([good[-1] ^ 1]),
        good.replace(b'"step": 3', b'"step": 4'),
    ]:
        saved.path.write_bytes(bad)
        with pytest.raises(ValueError):
            saved.restore(like=result)


def test_failed_publication_keeps_old_snapshot(tmp_path, monkeypatch):
    saved = Checkpoint(tmp_path / "restart", "trial")
    a = np.arange(3.0)
    saved.save(1, a)

    def fail(*args):
        raise OSError("disk full")

    monkeypatch.setattr("loopty.stdlib.checkpoints.os.replace", fail)
    with pytest.raises(OSError):
        saved.save(2, 2 * a)
    n, value = saved.restore(like=a)
    assert n == 1
    np.testing.assert_array_equal(value, a)
    assert list(tmp_path.iterdir()) == [saved.path]
    for bad in [-1, True, 0.5]:
        with pytest.raises(ValueError):
            saved.save(bad, a)
    with pytest.raises(ValueError):
        saved.save(0, np.array([a], dtype=object))


def test_rejoin_at_last_published_state(tmp_path):
    from loopty.stdlib.workers import Worker

    worker = Worker(checkpoint.__file__)
    initial = checkpoint.start()
    saved = checkpoint.snapshot(tmp_path / "restart", initial)
    saved.save(0, initial)
    with pytest.raises(ConnectionError, match="simulated"):
        with worker.connect() as first:
            checkpoint.advance(first, saved, fail=True)
    assert saved.restore(like=initial)[0] == 4
    with worker.connect() as second:
        actual = checkpoint.advance(second, saved)
    assert saved.restore(like=initial)[0] == 10
    for _ in range(10):
        initial[1:-1] = (initial[:-2] + 2 * initial[1:-1] + initial[2:]) / 4
    np.testing.assert_array_equal(initial, actual)
