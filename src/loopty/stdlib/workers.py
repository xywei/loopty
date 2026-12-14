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
_VERSION = "loopty.worker.v2"
# Fixed-width scalar formats only. No user-supplied dtype expressions.
_DTYPES = {
    k: np.dtype("<" + k)
    for k in (
        "i1",
        "i2",
        "i4",
        "i8",
        "u1",
        "u2",
        "u4",
        "u8",
        "f2",
        "f4",
        "f8",
        "c8",
        "c16",
        "b1",
    )
}
_MAX_ARRAYS = 16
_MAX_SLOTS = 256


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


def _descriptor(x):
    if not isinstance(x, np.ndarray):
        raise ValueError("expected a numeric NumPy array")
    code = x.dtype.str[1:]
    if code not in _DTYPES or x.dtype.metadata or x.dtype.fields:
        raise ValueError("expected a fixed-width numeric dtype")
    if not 1 <= x.size <= _LIMIT or x.ndim > 8:
        raise ValueError("expected a nonempty array within capacity, rank at most 8")
    return [code, list(x.shape)]


def _layout(desc):
    # Bound all dimensions before reading bytes or constructing an array.
    if not (
        type(desc) is list
        and len(desc) == 2
        and type(desc[0]) is str
        and desc[0] in _DTYPES
        and type(desc[1]) is list
        and len(desc[1]) <= 8
        and all(type(n) is int and 1 <= n <= _LIMIT for n in desc[1])
        and math.prod(desc[1]) <= _LIMIT
    ):
        raise ConnectionError("invalid worker array descriptor")
    return _DTYPES[desc[0]], tuple(desc[1])


def _layouts(descriptors, live=0):
    if type(descriptors) is not list or not 1 <= len(descriptors) <= _MAX_ARRAYS:
        raise ConnectionError("invalid worker array count")
    layouts = [_layout(d) for d in descriptors]
    if live + sum(math.prod(shape) for _, shape in layouts) > _LIMIT:
        raise ConnectionError("worker capacity exceeded")
    return layouts


def _array(x):
    code, _ = _descriptor(x)
    return x.astype(_DTYPES[code], copy=False).tobytes(order="C")


def _receive(stream, count, dtype=_DTYPES["f8"]):
    if type(count) is not int or not 1 <= count <= _LIMIT:
        raise ConnectionError("invalid worker payload size")
    size = count * dtype.itemsize
    data = stream.read(size)
    if len(data) != size:
        raise ConnectionError("truncated worker payload")
    return np.frombuffer(data, dtype=dtype).astype(dtype.newbyteorder("="))


def _unpack(stream, desc):
    dtype, shape = _layout(desc)
    return _receive(stream, math.prod(shape), dtype).reshape(shape)


def _vector(x):
    if (
        not isinstance(x, np.ndarray)
        or x.ndim != 1
        or x.dtype.kind != "f"
        or x.itemsize != 8
    ):
        raise ValueError("expected an FP64 vector")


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
    """Serve preinstalled functions returning a numeric array or tuple of arrays.

    Call from the script's --worker branch. Function arguments are positional.
    Resident inputs to invoke are isolated snapshots. Only apply can replace
    a live value. An operation failure terminates this session.
    """
    functions = {_name(key): f for key, f in operations.items()}
    inp, out = sys.stdin.buffer, sys.stdout.buffer
    _header(out, version=_VERSION, digest=_digest(script), machine=platform.machine())
    slots = {}
    next_id = 0
    live = 0

    def dispatch(request):
        # Keep temporary references inside this call. A later release should
        # drop the final reference even if the connection remains idle.
        nonlocal live, next_id
        action = request["action"]
        if action == "ping":
            _header(out, ok=True)
            return True
        if action == "release":
            live -= slots.pop(request["slot"]).size
            _header(out, ok=True)
            return True

        # A descriptor on the wire is either a slot ID or [dtype, shape].
        # Count distinct payloads and repeated resident arguments separately.
        specs = request["inputs"]
        if type(specs) is not list or not 1 <= len(specs) <= _MAX_ARRAYS:
            raise ConnectionError("invalid worker input count")
        descs = [_descriptor(slots[d]) if type(d) is int else d for d in specs]
        _layouts(descs)
        if live + sum(math.prod(d[1]) for d in specs if type(d) is list) > _LIMIT:
            raise ConnectionError("resident capacity exceeded")
        args = [slots[d] if type(d) is int else _unpack(inp, d) for d in specs]
        try:
            if action in ("get", "put"):
                (result,) = args
            elif action == "invoke":
                # Each operand has independent storage, even when the
                # caller passes the same handle twice.
                result = functions[request["operation"]](
                    *(
                        x.copy() if type(d) is int else x
                        for x, d in zip(args, specs, strict=True)
                    )
                )
            elif action in ("apply", "call"):
                (result,) = args
                _vector(result)
                size = result.size
                operation = functions[request["operation"]]
                for _ in range(_repeat(request["repeat"])):
                    result = operation(result)
                    _vector(result)
                    if result.shape != (size,) or result.dtype != np.float64:
                        raise ValueError("worker must preserve FP64 shape")
                if action == "apply":
                    slots[specs[0]] = result.copy()
                    _header(out, ok=True)
                    return True
            else:
                raise ValueError("unknown request")
            multiple = isinstance(result, tuple)
            outputs = result if multiple else (result,)
            if not 1 <= len(outputs) <= _MAX_ARRAYS:
                raise ValueError("invalid result count")
            descs = [_descriptor(x) for x in outputs]
            keep = request["keep"]
            _layouts(descs, live if keep else 0)
            if keep:
                if len(slots) + len(outputs) > _MAX_SLOTS:
                    raise ValueError("too many resident arrays")
                # Publish new handles only after validating all outputs.
                for x in outputs:
                    slots[next_id] = x.astype(x.dtype.newbyteorder("="), order="C")
                    live += x.size
                    next_id += 1
        except Exception as exc:
            # Report a computation error separately from a lost reply.
            _header(out, failed=type(exc).__name__[:100])
            return False
        _header(out, outputs=descs, multiple=multiple)
        if not keep:
            for x in outputs:
                out.write(_array(x))
            out.flush()
        return True

    while (request := _read(inp, eof=True)) is not None:
        if not dispatch(request):
            return


@dataclass(frozen=True, eq=False)
class Resident:
    """An opaque handle valid only on its originating connection."""

    count: int
    shape: tuple[int, ...] = ()
    dtype: np.dtype = np.dtype("float64")


class Session:
    """A synchronous stream. A lost reply invalidates all resident handles."""

    def __init__(self, process, script, timeout):
        self._process = process
        self._timeout = timeout
        self._lock = Lock()
        self._slots = {}
        self._next_id = 0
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

    def _slot(self, handle):
        if not isinstance(handle, Resident) or handle not in self._slots:
            raise ValueError("foreign or released handle")
        return self._slots[handle]

    def _request(self, action, *args, keep=False, **options):
        with self._lock:
            if self._closed:
                raise ConnectionError("worker session closed")
            if type(keep) is not bool:
                raise TypeError("keep must be a boolean")
            if action == "release":
                options["slot"] = self._slot(args[0])
            if action in ("apply", "get"):
                self._slot(args[0])
            if len(args) > _MAX_ARRAYS:
                raise ValueError("too many worker inputs")
            if action not in ("ping", "release"):
                specs = []
                total = sent = 0
                for x in args:
                    if isinstance(x, Resident):
                        specs.append(self._slot(x))
                        total += x.count
                    else:
                        specs.append(_descriptor(x))
                        total += x.size
                        sent += x.size
                if total > _LIMIT or self._live + sent > _LIMIT:
                    raise ValueError("resident capacity exceeded")
                options.update(inputs=specs, keep=keep)
            p = self._process
            with self._exchange():
                _header(p.stdin, action=action, **options)
                for x in args:
                    if isinstance(x, np.ndarray):
                        payload = _array(x)
                        p.stdin.write(payload)
                        self.sent_bytes += len(payload)
                p.stdin.flush()
                response = _read(p.stdout)
                if "failed" in response:
                    raise RuntimeError(f"worker operation failed: {response['failed']}")
                if action in ("ping", "apply", "release"):
                    if response != {"ok": True}:
                        raise ConnectionError("expected worker acknowledgement")
                    if action == "release":
                        self._live -= args[0].count
                        del self._slots[args[0]]
                    return
                descs = response.get("outputs")
                layouts = _layouts(descs, self._live if keep else 0)
                multiple = response.get("multiple")
                if type(multiple) is not bool or not multiple and len(descs) != 1:
                    raise ConnectionError("invalid worker result arity")
                if action != "invoke":
                    x = args[0]
                    if multiple or descs != [[x.dtype.str[1:], list(x.shape)]]:
                        raise ConnectionError("worker changed shape or dtype")
                if keep:
                    if len(self._slots) + len(descs) > _MAX_SLOTS:
                        raise ConnectionError("too many resident arrays")
                    results = []
                    for dtype, shape in layouts:
                        ref = Resident(math.prod(shape), shape, dtype.newbyteorder("="))
                        self._slots[ref] = self._next_id
                        self._next_id += 1
                        self._live += ref.count
                        results.append(ref)
                else:
                    results = [_unpack(p.stdout, d) for d in descs]
                    self.received_bytes += sum(x.nbytes for x in results)
                return tuple(results) if multiple else results[0]

    def ping(self):
        self._request("ping")

    def call(self, operation: str, x: np.ndarray) -> np.ndarray:
        """Call a shape-preserving FP64 vector operation."""
        _vector(x)
        return self._request("call", x, operation=_name(operation), repeat=1)

    def invoke(self, operation: str, *inputs: np.ndarray | Resident, keep=False):
        """Call a named worker operation with positional numeric arrays or handles.

        Return a single array or a tuple as supplied by the operation.
        keep=True returns a corresponding handle or tuple of handles instead,
        leaving inputs unchanged. Release every handle after its last use.
        """
        if not inputs:
            raise ValueError("expected one or more inputs")
        return self._request("invoke", *inputs, operation=_name(operation), keep=keep)

    def put(self, x: np.ndarray) -> Resident:
        if not isinstance(x, np.ndarray):
            raise ValueError("expected a numeric array")
        return self._request("put", x, keep=True)

    def apply(self, operation: str, handle: Resident, *, repeat: int = 1) -> None:
        """Replace a resident FP64 vector after each invocation."""
        if isinstance(handle, Resident) and (
            len(handle.shape) != 1 or handle.dtype != np.float64
        ):
            raise ValueError("expected a resident FP64 vector")
        self._request(
            "apply", handle, operation=_name(operation), repeat=_repeat(repeat)
        )

    def get(self, handle: Resident) -> np.ndarray:
        return self._request("get", handle)

    def release(self, handle: Resident) -> None:
        self._request("release", handle)


_TOKEN = r"[a-zA-Z0-9][a-zA-Z0-9._-]*"


def ssh(host: str) -> list[str]:
    """Return noninteractive SSH arguments for a known host alias."""
    if not isinstance(host, str) or not re.fullmatch(_TOKEN, host):
        raise ValueError("expected an SSH host alias")
    return [
        "ssh",
        "-T",
        "-oBatchMode=yes",
        "-oStrictHostKeyChecking=yes",
        "-oConnectTimeout=10",
        "-oServerAliveInterval=15",
        "-oServerAliveCountMax=2",
        host,
    ]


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
            ssh(self.host)
            if not re.fullmatch(_TOKEN, Path(self.script).name) or not all(
                re.fullmatch(_TOKEN, part) for part in self.directory.split("/")
            ):
                raise ValueError("expected a simple relative worker path")

    def _command(self):
        if self.host is None:
            return [sys.executable, str(Path(self.script).resolve()), "--worker"]
        return [
            *ssh(self.host),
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


def resident(
    worker: Session, operations: Mapping[str, str], *, outputs: tuple[str, ...]
):
    """Lower a serial ExecutionPlan to named operations on one live worker.

    For each event, reads supply positional arguments and writes name outputs
    in return order. Each write creates a fresh value. Inputs are borrowed
    handles. The caller owns returned handles, keyed by output name. Release
    intermediate versions after their last use. The author must establish
    that the operation bindings implement the declared effects.
    """
    bindings = {name: _name(op) for name, op in operations.items()}
    if (
        not isinstance(outputs, tuple)
        or not outputs
        or len(set(outputs)) != len(outputs)
    ):
        raise ValueError("expected distinct output names")

    def lower(plan):
        plan.check().require()
        if bindings.keys() != {e.name for e in plan.events}:
            raise ValueError("bind exactly one operation per event")
        if len({e.agent for e in plan.events}) != 1:
            raise ValueError("expected one worker")
        # Compute the live resource names at every boundary backwards.
        # A write hides any previous version, even for a read-modify-write.
        live = set(outputs)
        after = {}
        for e in reversed(plan.events):
            if e.asynchronous or not e.reads or not e.writes:
                raise ValueError(
                    "expected synchronous operations with inputs and outputs"
                )
            after[e.name] = live
            live = live.difference(e.writes).union(e.reads)
        if not set(outputs).issubset({k for e in plan.events for k in e.writes}):
            raise ValueError("each output needs a writer")

        def run(**inputs: Resident):
            if inputs.keys() != live:
                raise ValueError(f"expected resident inputs {sorted(live)}")
            for ref in inputs.values():
                worker._slot(ref)
            values = dict(inputs)
            owned = set()
            try:
                for e in plan.events:
                    new = worker.invoke(
                        bindings[e.name], *(values[k] for k in e.reads), keep=True
                    )
                    refs = new if isinstance(new, tuple) else (new,)
                    owned.update(refs)
                    if len(refs) != len(e.writes):
                        raise ValueError(f"wrong result count from {e.name}")
                    values.update(zip(e.writes, refs, strict=True))
                    retained = {values[k] for k in after[e.name]}
                    for ref in owned - retained:
                        worker.release(ref)
                        owned.remove(ref)
                return {k: values[k] for k in outputs}
            except Exception:
                # A transport failure invalidates every slot in the session.
                # For local errors free only the plan's own temporary values.
                if not worker._closed:
                    for ref in owned:
                        worker.release(ref)
                raise

        return run

    return lower
