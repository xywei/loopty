"""Test actual worker processes without network access."""

import io
import struct
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from benchmarks.fixtures import ray_batch, resident_batch, ssh_call

from loopty.stdlib.workers import Resident, Worker, _array, _read, _receive


def test_wire():
    data = _array(np.array([1.25], dtype=">f8"))
    assert data == struct.pack("<d", 1.25)
    np.testing.assert_array_equal(_receive(io.BytesIO(data), 1), [1.25])
    for bad in [0, True, -1, 1_000_001]:
        with pytest.raises(ConnectionError):
            _receive(io.BytesIO(), bad)
    with pytest.raises(ConnectionError):
        _receive(io.BytesIO(data[:-1]), 1)
    for invalid in (b"x" * 4096 + b"\n", b"[]\n", b"?\n", b""):
        with pytest.raises(ConnectionError):
            _read(io.BytesIO(invalid))


def test_worker_uses_only_preconfigured_alias():
    for host in ["-oProxyCommand", "two words", "a;b", ""]:
        with pytest.raises(ValueError):
            Worker("ssh_call.py", host)
    for name in ["../other", "/home", "a;exit", "foo bar", "one/../../two"]:
        with pytest.raises(ValueError):
            Worker("ssh_call.py", "lab", name)
    with pytest.raises(ValueError):
        Worker("x.py;exit", "lab")
    cmd = Worker("/path/ssh_call.py", "lab")._command()
    assert "-oStrictHostKeyChecking=yes" in cmd and "-oBatchMode=yes" in cmd
    assert cmd[-2:] == [
        "lab",
        "cd loopty-worker && exec .venv/bin/python ssh_call.py --worker",
    ]


def test_session_repeated_requests():
    with Worker(ray_batch.__file__).connect() as worker:
        for n in [3, 17]:
            data = np.linspace(0, 3, n)
            np.testing.assert_allclose(
                worker.call("run", data), ray_batch.reference(data), atol=1e-13
            )


def test_residence_and_ownership():
    x = np.zeros(17)
    x[8] = 1
    with Worker(resident_batch.__file__).connect() as w:
        w.ping()
        a = w.put(x)
        b = w.put(x)
        with pytest.raises(ValueError, match="capacity"):
            w.put(np.zeros(1_000_000))
        with pytest.raises(ValueError, match="foreign"):
            w.get(Resident(len(x)))
        for bad in (0, True, 10_001):
            with pytest.raises(ValueError):
                w.apply("advance", a, repeat=bad)
        w.apply("advance", a, repeat=2)
        assert not w.received_bytes
        assert w.get(a)[8] == 0.375
        np.testing.assert_array_equal(w.get(b), x)
        w.release(a)
        with pytest.raises(ValueError, match="released"):
            w.get(a)
        w.release(b)
    with pytest.raises(ConnectionError):
        w.get(b)
    with Worker(ssh_call.__file__).connect() as other:
        with pytest.raises(ValueError, match="foreign"):
            other.get(b)
        for invalid in [x.reshape(1, -1), x.astype(np.float32), None]:
            with pytest.raises(ValueError, match="FP64"):
                other.call("degrees", invalid)
        with ThreadPoolExecutor(3) as pool:
            values = list(
                pool.map(
                    lambda i: other.call("degrees", np.array([float(i)]))[0], range(4)
                )
            )
        np.testing.assert_allclose(values, 32 + np.arange(4) * 1.8)
        with pytest.raises(RuntimeError, match="operation failed"):
            other.call("unregistered", x)
        with pytest.raises(ConnectionError):
            other.ping()


def test_deadline_and_version_mismatch(tmp_path, monkeypatch):
    def fake(code):
        monkeypatch.setattr(Worker, "_command", lambda _: [sys.executable, "-c", code])

    script = Path(ssh_call.__file__)
    fake("import time; time.sleep(10)")
    with pytest.raises(TimeoutError):
        with Worker(script, timeout=0.15).connect():
            pytest.fail("accepted stalled worker")
    fake("""print('{"version":"old"}')""")
    with pytest.raises(ValueError, match="differs"):
        with Worker(script).connect():
            pytest.fail("accepted a different script")
