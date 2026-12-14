"""Coordinator-side adapters for trusted, preinstalled numeric workers.

One process per connection. Calls on a connection are serialized. Only
named local functions may run. Standard output is reserved for the protocol.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import re
import subprocess
import sys
from collections.abc import Callable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import Lock, Timer

import numpy as np

_LIMIT = 1_000_000
_REPEATS = 10_000
_VERSION = "loopty.worker.v1"


def _header(stream, **fields):
    encoded = json.dumps(fields).encode("ascii") + b"\n"
    if len(encoded) > 4096:
        raise ValueError("worker header too large")
    stream.write(encoded)
    stream.flush()


def _read(stream, *, eof=False):
    line = stream.readline(4097)
    if eof and not line:
        return None
    if not line.endswith(b"\n") or len(line) > 4096:
        raise ConnectionError("missing or oversized worker header")
    try:
        value = json.loads(line)
    except (ValueError, RecursionError) as exc:
        raise ConnectionError("invalid worker header") from exc
    if not isinstance(value, dict):
        raise ConnectionError("expected a worker header")
    return value


def _array(x, count=None):
    if (
        not isinstance(x, np.ndarray)
        or x.ndim != 1
        or x.dtype.kind != "f"
        or x.itemsize != 8
        or not 1 <= len(x) <= _LIMIT
        or count is not None
        and len(x) != count
    ):
        raise ValueError(f"expected 1 to {_LIMIT} FP64 values, preserving shape")
    return x.astype("<f8", copy=False).tobytes()


def _receive(stream, count):
    if type(count) is not int or not 1 <= count <= _LIMIT:
        raise ConnectionError("invalid worker payload size")
    data = stream.read(count * 8)
    if len(data) != count * 8:
        raise ConnectionError("truncated worker payload")
    return np.frombuffer(data, dtype="<f8").astype(np.float64)


def _digest(script):
    return hashlib.sha256(Path(script).read_bytes()).hexdigest()


def _name(value):
    if not isinstance(value, str) or not value.isidentifier() or len(value) > 100:
        raise ValueError("expected a short operation identifier")
    return value


def _repeat(value):
    if type(value) is not int or not 1 <= value <= _REPEATS:
        raise ValueError(f"repeat must be between 1 and {_REPEATS}")
    return value


def serve(script: str, operations: Mapping[str, Callable]) -> None:
    """Serve the script's own synchronous, shape-preserving FP64 operations.

    Call from the script's --worker branch. Operations may mutate their
    argument. Return the result array. Any failure terminates this session.
    """
    functions = {_name(key): f for key, f in operations.items()}
    inp, out = sys.stdin.buffer, sys.stdout.buffer
    _header(out, version=_VERSION, digest=_digest(script), machine=platform.machine())
    slots = {}
    next_id = 0
    live = 0
    while (request := _read(inp, eof=True)) is not None:
        action = request["action"]
        if action == "ping":
            _header(out, ok=True)
            continue
        if action in ("put", "call"):
            x = _receive(inp, request["count"])
            if len(x) + live > _LIMIT:
                raise ValueError("resident capacity exceeded")
            if action == "put":
                slots[next_id] = x
                live += len(x)
                _header(out, slot=next_id)
                next_id += 1
                continue
        else:
            slot = request["slot"]
            x = slots[slot]
            if action == "release":
                live -= len(slots.pop(slot))
                _header(out, ok=True)
                continue
        size = len(x)
        if action in ("apply", "call"):
            try:
                operation = functions[request["operation"]]
                for _ in range(_repeat(request["repeat"])):
                    x = operation(x)
                    if (
                        not isinstance(x, np.ndarray)
                        or x.shape != (size,)
                        or x.dtype != np.float64
                    ):
                        raise ValueError("worker must preserve FP64 shape")
            except Exception as exc:
                # An application error must not trigger lost-link recovery.
                _header(out, failed=type(exc).__name__[:100])
                return
            if action == "apply":
                # Detach views and any buffers reused by the implementation.
                slots[slot] = x.copy()
                _header(out, ok=True)
                continue
        elif action != "get":
            raise ValueError("unknown request")
        _header(out, count=size)
        out.write(_array(x, size))
        out.flush()


@dataclass(frozen=True, eq=False)
class Resident:
    """An opaque handle valid only on its originating connection."""

    count: int


class Session:
    """A synchronous stream. A lost reply invalidates all resident handles."""

    def __init__(self, process, script, timeout):
        self._process = process
        self._timeout = timeout
        self._lock = Lock()
        self._slots = {}
        self._live = 0
        self.sent_bytes = self.received_bytes = 0
        self._closed = False
        with self._exchange():
            info = _read(process.stdout)
            if info.get("version") != _VERSION or info.get("digest") != _digest(script):
                raise ValueError("worker script or protocol differs")
            self.machine = info["machine"]

    @contextmanager
    def _exchange(self):
        if self._closed:
            raise ConnectionError("worker session closed")
        p = self._process
        expired = False

        def abort():
            nonlocal expired
            expired = True
            p.kill()

        timer = Timer(self._timeout, abort)
        timer.start()
        try:
            yield
        except BaseException as error:
            self._closed = True
            if expired:
                raise TimeoutError("worker deadline expired") from error
            raise
        finally:
            timer.cancel()
            timer.join()

    def _request(self, action, *, data=None, handle=None, **options):
        with self._lock:
            if self._closed:
                raise ConnectionError("worker session closed")
            if action in ("release", "apply", "get"):
                if not isinstance(handle, Resident) or handle not in self._slots:
                    raise ValueError("foreign or released handle")
                options["slot"] = self._slots[handle]
                count = handle.count
            if action in ("put", "call"):
                payload = _array(data)
                count = options["count"] = len(data)
                if count + self._live > _LIMIT:
                    raise ValueError("resident capacity exceeded")
            p = self._process
            with self._exchange():
                _header(p.stdin, action=action, **options)
                if action in ("put", "call"):
                    self.sent_bytes += len(payload)
                    p.stdin.write(payload)
                    p.stdin.flush()
                response = _read(p.stdout)
                if "failed" in response:
                    raise RuntimeError(f"worker operation failed: {response['failed']}")
                if action in ("call", "get"):
                    if response != {"count": count}:
                        raise ConnectionError("unexpected result length")
                    result = _receive(p.stdout, count)
                    self.received_bytes += result.nbytes
                    return result
                if action == "put":
                    slot = response.get("slot")
                    if type(slot) is not int or slot in self._slots.values():
                        raise ConnectionError("invalid worker slot")
                    ref = Resident(count)
                    self._slots[ref] = slot
                    self._live += count
                    return ref
                if response != {"ok": True}:
                    raise ConnectionError("expected worker acknowledgement")
                if action == "release":
                    self._live -= count
                    del self._slots[handle]

    def ping(self):
        self._request("ping")

    def call(self, operation: str, x: np.ndarray) -> np.ndarray:
        return self._request("call", data=x, operation=_name(operation), repeat=1)

    def put(self, x: np.ndarray) -> Resident:
        return self._request("put", data=x)

    def apply(self, operation: str, handle: Resident, *, repeat: int = 1) -> None:
        """Replace a resident value after each invocation without returning it."""
        self._request(
            "apply", handle=handle, operation=_name(operation), repeat=_repeat(repeat)
        )

    def get(self, handle: Resident) -> np.ndarray:
        return self._request("get", handle=handle)

    def release(self, handle: Resident) -> None:
        self._request("release", handle=handle)


@dataclass(frozen=True)
class Worker:
    """Run a trusted script locally or at the same basename under a remote home.

    The remote directory must already contain .venv/bin/python and the script.
    SSH uses the coordinator's existing host configuration and known keys.
    """

    script: str | Path
    host: str | None = None
    directory: str = "loopty-worker"
    timeout: float = 120

    def __post_init__(self):
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("expected a finite positive timeout")
        if self.host is not None:
            token = r"[a-zA-Z0-9][a-zA-Z0-9._-]*"
            if not re.fullmatch(token, self.host):
                raise ValueError("expected an SSH host alias")
            if not re.fullmatch(token, Path(self.script).name) or not all(
                re.fullmatch(token, part) for part in self.directory.split("/")
            ):
                raise ValueError("expected a simple relative worker path")

    def _command(self):
        if self.host is None:
            return [sys.executable, str(Path(self.script).resolve()), "--worker"]
        return [
            "ssh",
            "-T",
            "-oBatchMode=yes",
            "-oStrictHostKeyChecking=yes",
            "-oConnectTimeout=10",
            "-oServerAliveInterval=15",
            "-oServerAliveCountMax=2",
            self.host,
            f"cd {self.directory} && exec .venv/bin/python "
            f"{Path(self.script).name} --worker",
        ]

    @contextmanager
    def connect(self):
        """Start one persistent process and discard its state on exit."""
        with subprocess.Popen(
            self._command(), stdin=subprocess.PIPE, stdout=subprocess.PIPE
        ) as p:
            try:
                session = Session(p, self.script, self.timeout)
                try:
                    yield session
                finally:
                    session._closed = True
            finally:
                try:
                    p.stdin.close()
                except BrokenPipeError:
                    pass
                try:
                    p.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    p.kill()
