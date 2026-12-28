"""Pluggable MPI communicator backends (LoopbackMPIComm, MPI4PyComm) & halo exchange."""

from __future__ import annotations

import abc
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from loopty.pipeline.mpi.types import (
    _T,
    CSRRankHalo,
    MPICommError,
    _normalize_reduce_op,
    _require_int,
)

if TYPE_CHECKING:
    import numpy as np


class MPIRequest(abc.ABC):
    """Handle for an in-flight non-blocking MPI send or receive."""

    @abc.abstractmethod
    def wait(self) -> None:
        """Block until the associated transfer has completed."""


class MPICommAdapter(abc.ABC):
    """Pluggable communicator interface for Loopty's distributed MPI runtime."""

    @property
    @abc.abstractmethod
    def rank(self) -> int: ...

    @property
    @abc.abstractmethod
    def size(self) -> int: ...

    @abc.abstractmethod
    def isend(self, buf: np.ndarray, dest: int, tag: int = 0) -> MPIRequest: ...

    @abc.abstractmethod
    def irecv(self, buf: np.ndarray, source: int, tag: int = 0) -> MPIRequest: ...

    def waitall(self, requests: Sequence[MPIRequest]) -> None:
        for req in requests:
            req.wait()

    @abc.abstractmethod
    def allreduce(self, data: Any, op: str = "sum") -> Any: ...

    @abc.abstractmethod
    def allgather(self, data: Any) -> list[Any]: ...

    @abc.abstractmethod
    def barrier(self) -> None: ...

    def neighbor_alltoallv(
        self,
        send_map: Mapping[int, np.ndarray],
        recv_map: Mapping[int, np.ndarray],
        *,
        tag_map_send: Mapping[int, int] | None = None,
        tag_map_recv: Mapping[int, int] | None = None,
        tag_base: int = 20_000,
    ) -> list[MPIRequest]:
        """Post non-blocking irregular neighbor all-to-allv exchanges.

        Posts all receives before sends (standard deadlock-free MPI pattern)
        and returns request handles so the caller can overlap interior compute
        before calling :meth:`waitall`.
        """
        reqs: list[MPIRequest] = []
        for peer in sorted(recv_map):
            tag = (
                tag_map_recv[peer]
                if tag_map_recv is not None and peer in tag_map_recv
                else tag_base + self.rank
            )
            reqs.append(self.irecv(recv_map[peer], source=peer, tag=tag))
        for peer in sorted(send_map):
            tag = (
                tag_map_send[peer]
                if tag_map_send is not None and peer in tag_map_send
                else tag_base + peer
            )
            reqs.append(self.isend(send_map[peer], dest=peer, tag=tag))
        return reqs


class _LoopbackSendRequest(MPIRequest):
    __slots__ = ("_done",)

    def __init__(self) -> None:
        self._done = True

    def wait(self) -> None:
        return None


class _LoopbackRecvRequest(MPIRequest):
    __slots__ = ("_fabric", "_source", "_dest", "_tag", "_buf", "_done")

    def __init__(
        self,
        fabric: LoopbackFabric,
        source: int,
        dest: int,
        tag: int,
        buf: np.ndarray,
    ) -> None:
        self._fabric = fabric
        self._source = source
        self._dest = dest
        self._tag = tag
        self._buf = buf
        self._done = False

    def wait(self) -> None:
        if self._done:
            return
        payload, ready_at = self._fabric._pop_message(
            self._source, self._dest, self._tag
        )
        rem = ready_at - time.perf_counter()
        if rem > 0.0:
            time.sleep(rem)
        import numpy as np

        expected_bytes = self._buf.nbytes
        if len(payload) != expected_bytes:
            raise MPICommError(
                f"LoopbackMPIComm recv size mismatch on (src={self._source}, "
                f"dst={self._dest}, tag={self._tag}): got {len(payload)} bytes, "
                f"expected {expected_bytes}"
            )
        if expected_bytes > 0:
            arr = np.frombuffer(payload, dtype=self._buf.dtype).reshape(self._buf.shape)
            np.copyto(self._buf, arr)
        self._done = True


class LoopbackFabric:
    """Thread-safe in-process multi-rank message fabric for deterministic tests."""

    def __init__(self, size: int, *, simulated_latency_s: float = 0.0) -> None:
        self.size = _require_int(size, "size", minimum=1)
        if simulated_latency_s < 0.0:
            raise ValueError("simulated_latency_s must be >= 0.0")
        self.simulated_latency_s = float(simulated_latency_s)
        self._cond = threading.Condition()
        self._mailboxes: dict[tuple[int, int, int], deque[tuple[bytes, float]]] = {}
        self._aborted: BaseException | None = None

        # Collective state (generation-isolated)
        self._barrier_gen = 0
        self._barrier_count = 0
        self._coll_gen = 0
        self._coll_slots: dict[int, Any] = {}
        self._coll_results: dict[int, Any] = {}

    def abort(self, exc: BaseException) -> None:
        with self._cond:
            if self._aborted is None:
                self._aborted = exc
            self._cond.notify_all()

    def _check_aborted_locked(self) -> None:
        if self._aborted is not None:
            raise MPICommError(
                f"LoopbackFabric aborted by peer rank: {self._aborted!r}"
            ) from self._aborted

    def _push_message(self, source: int, dest: int, tag: int, payload: bytes) -> None:
        ready_at = time.perf_counter() + self.simulated_latency_s
        with self._cond:
            self._check_aborted_locked()
            key = (source, dest, tag)
            self._mailboxes.setdefault(key, deque()).append((payload, ready_at))
            self._cond.notify_all()

    def _pop_message(self, source: int, dest: int, tag: int) -> tuple[bytes, float]:
        key = (source, dest, tag)
        with self._cond:
            while True:
                self._check_aborted_locked()
                q = self._mailboxes.get(key)
                if q:
                    return q.popleft()
                self._cond.wait(timeout=0.05)

    def _barrier(self) -> None:
        if self.size == 1:
            return
        with self._cond:
            gen = self._barrier_gen
            self._barrier_count += 1
            if self._barrier_count == self.size:
                self._barrier_count = 0
                self._barrier_gen += 1
                self._cond.notify_all()
                return
            while self._barrier_gen == gen:
                self._check_aborted_locked()
                self._cond.wait(timeout=0.05)

    def _collective(
        self, rank: int, value: Any, combine: Callable[[list[Any]], Any]
    ) -> Any:
        if self.size == 1:
            return combine([value])
        with self._cond:
            gen = self._coll_gen
            self._coll_slots[rank] = value
            if len(self._coll_slots) == self.size:
                ordered = [self._coll_slots[r] for r in range(self.size)]
                self._coll_results[gen] = combine(ordered)
                self._coll_slots.clear()
                self._coll_gen += 1
                self._cond.notify_all()
                return self._coll_results[gen]
            while self._coll_gen == gen:
                self._check_aborted_locked()
                self._cond.wait(timeout=0.05)
            return self._coll_results[gen]


def _reduce_values(values: list[Any], op: str) -> Any:
    import numpy as np

    key = _normalize_reduce_op(op)
    first = values[0]
    is_arr = isinstance(first, np.ndarray)
    arrs = [np.asarray(v) for v in values]
    if key == "sum":
        acc = arrs[0].copy()
        for a in arrs[1:]:
            acc = acc + a
    elif key == "prod":
        acc = arrs[0].copy()
        for a in arrs[1:]:
            acc = acc * a
    elif key == "max":
        acc = arrs[0].copy()
        for a in arrs[1:]:
            acc = np.maximum(acc, a)
    else:  # min
        acc = arrs[0].copy()
        for a in arrs[1:]:
            acc = np.minimum(acc, a)
    if is_arr:
        return acc
    return acc.item()


class LoopbackMPIComm(MPICommAdapter):
    """Zero-dependency deterministic multi-rank MPI communicator simulator.

    Simulates ``P = 1, 2, ..., N`` ranks in-process with real message buffers,
    tag matching, non-blocking ``isend``/``irecv``/``waitall``, collectives,
    and optional simulated wire latency to measure genuine compute/comm overlap.
    """

    def __init__(
        self,
        rank: int = 0,
        size: int = 1,
        fabric: LoopbackFabric | None = None,
        *,
        simulated_latency_s: float = 0.0,
    ) -> None:
        r = _require_int(rank, "rank", minimum=0)
        p = _require_int(size, "size", minimum=1)
        if r >= p:
            raise ValueError(f"rank {r} must be < size {p}")
        self._rank = r
        self._size = p
        self._fabric = (
            fabric
            if fabric is not None
            else LoopbackFabric(p, simulated_latency_s=simulated_latency_s)
        )
        if self._fabric.size != p:
            raise ValueError(
                f"fabric.size ({self._fabric.size}) != comm size ({p})"
            )

    @property
    def rank(self) -> int:
        return self._rank

    @property
    def size(self) -> int:
        return self._size

    @property
    def fabric(self) -> LoopbackFabric:
        return self._fabric

    @classmethod
    def create_world(
        cls, size: int, *, simulated_latency_s: float = 0.0
    ) -> tuple[LoopbackMPIComm, ...]:
        """Create ``size`` peer communicators attached to one shared fabric."""
        fabric = LoopbackFabric(size, simulated_latency_s=simulated_latency_s)
        return tuple(cls(rank=r, size=size, fabric=fabric) for r in range(size))

    @classmethod
    def run_world(
        cls,
        size: int,
        fn: Callable[[LoopbackMPIComm], _T],
        *,
        simulated_latency_s: float = 0.0,
    ) -> list[_T]:
        """Execute ``fn(comm)`` concurrently across ``size`` ranks."""
        comms = cls.create_world(size, simulated_latency_s=simulated_latency_s)
        if size == 1:
            return [fn(comms[0])]

        results: list[Any] = [None] * size
        errors: list[BaseException | None] = [None] * size

        def _worker(r: int) -> None:
            try:
                results[r] = fn(comms[r])
            except BaseException as exc:  # noqa: BLE001
                errors[r] = exc
                comms[r].fabric.abort(exc)

        threads = [
            threading.Thread(target=_worker, args=(r,), name=f"loopty-mpi-rank-{r}")
            for r in range(size)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        for err in errors:
            if err is not None:
                raise err
        return results

    def isend(self, buf: np.ndarray, dest: int, tag: int = 0) -> MPIRequest:
        import numpy as np

        d = _require_int(dest, "dest", minimum=0)
        if d >= self._size:
            raise MPICommError(f"invalid dest rank {d} for comm size {self._size}")
        arr = np.ascontiguousarray(buf)
        self._fabric._push_message(self._rank, d, int(tag), arr.tobytes())
        return _LoopbackSendRequest()

    def irecv(self, buf: np.ndarray, source: int, tag: int = 0) -> MPIRequest:
        s = _require_int(source, "source", minimum=0)
        if s >= self._size:
            raise MPICommError(f"invalid source rank {s} for comm size {self._size}")
        return _LoopbackRecvRequest(self._fabric, s, self._rank, int(tag), buf)

    def allreduce(self, data: Any, op: str = "sum") -> Any:
        import numpy as np

        key = _normalize_reduce_op(op)
        payload = data.copy() if isinstance(data, np.ndarray) else data
        res = self._fabric._collective(
            self._rank, payload, lambda vals: _reduce_values(vals, key)
        )
        return res.copy() if isinstance(res, np.ndarray) else res

    def allgather(self, data: Any) -> list[Any]:
        import numpy as np

        payload = data.copy() if isinstance(data, np.ndarray) else data
        gathered = self._fabric._collective(
            self._rank, payload, lambda vals: list(vals)
        )
        return [x.copy() if isinstance(x, np.ndarray) else x for x in gathered]

    def barrier(self) -> None:
        self._fabric._barrier()


class _MPI4PyRequest(MPIRequest):
    __slots__ = ("_req",)

    def __init__(self, req: Any) -> None:
        self._req = req

    def wait(self) -> None:
        self._req.Wait()


class MPI4PyComm(MPICommAdapter):
    """Real ``mpi4py`` non-blocking communicator backend."""

    def __init__(self, comm: Any = None) -> None:
        try:
            from mpi4py import MPI
        except ImportError as exc:
            raise MPICommError(
                "MPI4PyComm requires mpi4py; install mpi4py or use LoopbackMPIComm"
            ) from exc
        self._mpi = MPI
        self._comm = MPI.COMM_WORLD if comm is None else comm

    @property
    def rank(self) -> int:
        return int(self._comm.Get_rank())

    @property
    def size(self) -> int:
        return int(self._comm.Get_size())

    @property
    def raw(self) -> Any:
        return self._comm

    def isend(self, buf: np.ndarray, dest: int, tag: int = 0) -> MPIRequest:
        import numpy as np

        arr = np.ascontiguousarray(buf)
        return _MPI4PyRequest(self._comm.Isend(arr, dest=int(dest), tag=int(tag)))

    def irecv(self, buf: np.ndarray, source: int, tag: int = 0) -> MPIRequest:
        return _MPI4PyRequest(
            self._comm.Irecv(buf, source=int(source), tag=int(tag))
        )

    def waitall(self, requests: Sequence[MPIRequest]) -> None:
        if not requests:
            return
        raw_reqs = [
            r._req for r in requests if isinstance(r, _MPI4PyRequest)
        ]
        if len(raw_reqs) == len(requests):
            self._mpi.Request.Waitall(raw_reqs)
        else:
            for req in requests:
                req.wait()

    def allreduce(self, data: Any, op: str = "sum") -> Any:
        import numpy as np

        key = _normalize_reduce_op(op)
        mpi_op = {
            "sum": self._mpi.SUM,
            "max": self._mpi.MAX,
            "min": self._mpi.MIN,
            "prod": self._mpi.PROD,
        }[key]
        if isinstance(data, np.ndarray):
            send = np.ascontiguousarray(data)
            recv = np.empty_like(send)
            self._comm.Allreduce(send, recv, op=mpi_op)
            return recv
        return self._comm.allreduce(data, op=mpi_op)

    def allgather(self, data: Any) -> list[Any]:
        return list(self._comm.allgather(data))

    def barrier(self) -> None:
        self._comm.Barrier()


def is_mpi4py_available() -> bool:
    """Return ``True`` if ``mpi4py`` is importable without eagerly loading it."""
    import importlib.util

    return importlib.util.find_spec("mpi4py") is not None


def auto_comm(comm: Any = None) -> MPICommAdapter:
    """Wrap an existing ``MPICommAdapter`` / ``mpi4py`` comm, or pick default."""
    if isinstance(comm, MPICommAdapter):
        return comm
    if comm is not None:
        return MPI4PyComm(comm)
    if is_mpi4py_available():
        return MPI4PyComm()
    return LoopbackMPIComm(rank=0, size=1)


def allreduce_mpi(comm: Any, value: Any, *, op: str = "sum") -> Any:
    """Composable distributed collective reduction across all ranks."""
    adapter = auto_comm(comm)
    return adapter.allreduce(value, op=_normalize_reduce_op(op))


def _post_halo_exchange_csr(
    comm: MPICommAdapter,
    local_data: np.ndarray,
    rank_halo: CSRRankHalo,
    *,
    tag_base: int = 30_000,
) -> tuple[
    np.ndarray,
    dict[int, np.ndarray],
    list[MPIRequest],
    int,
    int,
    float,
    float,
]:
    """Stage 1 of irregular CSR halo exchange: pack & post non-blocking sends/recvs."""
    import numpy as np

    arr = np.ascontiguousarray(local_data)
    if arr.shape[0] != rank_halo.owned_len:
        raise ValueError(
            f"rank {rank_halo.rank}: local_data leading dim {arr.shape[0]} != "
            f"owned_len {rank_halo.owned_len}"
        )

    tail_shape = arr.shape[1:]
    ext = np.empty((rank_halo.extended_len, *tail_shape), dtype=arr.dtype)
    if rank_halo.owned_len > 0:
        ext[: rank_halo.owned_len] = arr

    t_pack0 = time.perf_counter()
    send_map: dict[int, np.ndarray] = {}
    tag_send: dict[int, int] = {}
    bytes_sent = 0
    for s in rank_halo.sends:
        idx = np.asarray(s.send_local_indices, dtype=np.intp)
        buf = np.ascontiguousarray(arr[idx])
        send_map[s.peer_rank] = buf
        tag_send[s.peer_rank] = tag_base + s.tag
        bytes_sent += buf.nbytes

    recv_map: dict[int, np.ndarray] = {}
    tag_recv: dict[int, int] = {}
    bytes_recv = 0
    for rec in rank_halo.recvs:
        buf = np.empty((len(rec.recv_global_indices), *tail_shape), dtype=arr.dtype)
        recv_map[rec.peer_rank] = buf
        tag_recv[rec.peer_rank] = tag_base + rec.tag
        bytes_recv += buf.nbytes
    t_pack = time.perf_counter() - t_pack0

    t_post0 = time.perf_counter()
    reqs = comm.neighbor_alltoallv(
        send_map,
        recv_map,
        tag_map_send=tag_send,
        tag_map_recv=tag_recv,
        tag_base=tag_base,
    )
    t_post = time.perf_counter() - t_post0
    return ext, recv_map, reqs, bytes_sent, bytes_recv, t_pack, t_post


def _complete_halo_exchange_csr(
    comm: MPICommAdapter,
    ext: np.ndarray,
    recv_map: Mapping[int, np.ndarray],
    reqs: Sequence[MPIRequest],
    rank_halo: CSRRankHalo,
) -> tuple[float, float]:
    """Stage 3a of irregular CSR halo exchange: waitall & unpack ghosts."""
    import numpy as np

    t_wait0 = time.perf_counter()
    comm.waitall(reqs)
    t_wait = time.perf_counter() - t_wait0

    t_unp0 = time.perf_counter()
    for rec in rank_halo.recvs:
        slots = np.asarray(rec.recv_ghost_slots, dtype=np.intp)
        ext[slots] = recv_map[rec.peer_rank]
    t_unpack = time.perf_counter() - t_unp0
    return t_wait, t_unpack


def halo_exchange_csr(
    comm: Any,
    local_data: np.ndarray,
    rank_halo: CSRRankHalo,
    *,
    tag_base: int = 30_000,
) -> tuple[np.ndarray, int, int]:
    """Perform an irregular CSR ghost exchange (e.g. FMM List-1/List-2 collar).

    Returns ``(extended_data, bytes_sent, bytes_recv)`` where
    ``extended_data[:owned_len]`` holds local owned data and
    ``extended_data[owned_len:]`` holds received remote ghosts indexed by
    ``rank_halo.ghost_slot_map``.
    """
    adapter = auto_comm(comm)
    ext, recv_map, reqs, b_sent, b_recv, _tp, _tpost = _post_halo_exchange_csr(
        adapter, local_data, rank_halo, tag_base=tag_base
    )
    _complete_halo_exchange_csr(adapter, ext, recv_map, reqs, rank_halo)
    return ext, b_sent, b_recv
