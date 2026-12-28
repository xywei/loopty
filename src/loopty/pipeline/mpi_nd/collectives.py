"""Verified N-D MPI collectives (allreduce & allgather)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

from loopty.pipeline.mpi import (
    MPICommAdapter,
    MPICommError,
    _normalize_reduce_op,
    auto_comm,
)

if TYPE_CHECKING:
    import numpy as np


# {{{ DistributedReduction: Verified Collectives (allreduce & allgather)


class DistributedReduction:
    """Verified distributed collective step (``allreduce`` / ``allgather``).

    Works identically over :class:`InProcessMPIComm` (``LoopbackMPIComm``) for
    deterministic unit/CI testing and :class:`MPI4PyCommAdapter`
    (``MPI4PyComm``) for live multi-node execution.
    """

    def __init__(
        self,
        op: str = "sum",
        *,
        kind: str = "allreduce",
        verify_shapes: bool = False,
    ) -> None:
        norm_kind = kind.strip().lower()
        if norm_kind not in ("allreduce", "allgather"):
            raise ValueError(
                f"unsupported collective kind {kind!r}; expected 'allreduce' or "
                "'allgather'"
            )
        self._kind = norm_kind
        self._op = (
            _normalize_reduce_op(op) if norm_kind == "allreduce" else "gather"
        )
        self._verify_shapes = bool(verify_shapes)

    @property
    def kind(self) -> str:
        return self._kind

    @property
    def op(self) -> str:
        return self._op

    @property
    def verify_shapes(self) -> bool:
        return self._verify_shapes

    def _check_consistent_metadata(self, comm: MPICommAdapter, data: Any) -> None:
        import numpy as np

        if isinstance(data, np.ndarray):
            meta = ("ndarray", tuple(int(s) for s in data.shape), str(data.dtype))
        else:
            meta = ("scalar", (), type(data).__name__)
        all_meta = comm.allgather(meta)
        ref = all_meta[0]
        for r, m in enumerate(all_meta[1:], start=1):
            if m != ref:
                raise MPICommError(
                    f"DistributedReduction({self._kind}, op={self._op!r}) shape/dtype "
                    f"mismatch across ranks: rank 0 has {ref}, rank {r} has {m}"
                )

    def execute(self, comm: Any, data: Any) -> Any:
        """Execute the configured collective across all ranks in ``comm``."""
        adapter = auto_comm(comm)
        if self._verify_shapes:
            self._check_consistent_metadata(adapter, data)
        if self._kind == "allreduce":
            return adapter.allreduce(data, op=self._op)
        return adapter.allgather(data)

    def __call__(self, comm: Any, data: Any) -> Any:
        return self.execute(comm, data)

    @staticmethod
    def allreduce(
        comm: Any,
        data: Any,
        *,
        op: str = "sum",
        verify_shapes: bool = False,
    ) -> Any:
        """Execute a verified ``allreduce`` (``sum``, ``max``, ``min``, ``prod``)."""
        return DistributedReduction(
            op=op, kind="allreduce", verify_shapes=verify_shapes
        ).execute(comm, data)

    @staticmethod
    def allgather(
        comm: Any,
        data: Any,
        *,
        verify_shapes: bool = False,
    ) -> list[Any]:
        """Execute a verified ``allgather`` across all ranks."""
        return DistributedReduction(
            kind="allgather", verify_shapes=verify_shapes
        ).execute(comm, data)

    @staticmethod
    def allgather_concat(
        comm: Any,
        data: np.ndarray,
        *,
        axis: int = 0,
    ) -> np.ndarray:
        """Allgather local NumPy arrays and concatenate them along ``axis``."""
        import numpy as np

        adapter = auto_comm(comm)
        parts = [np.asarray(p) for p in adapter.allgather(np.ascontiguousarray(data))]
        non_empty = [p for p in parts if p.shape[axis] > 0]
        return np.concatenate(non_empty, axis=axis) if non_empty else parts[0].copy()

    @staticmethod
    def dot(comm: Any, a_local: np.ndarray, b_local: np.ndarray) -> float:
        """Compute exact distributed global dot product ``sum_r (a_r . b_r)``."""
        import numpy as np

        a = np.asarray(a_local)
        b = np.asarray(b_local)
        if a.shape != b.shape:
            raise ValueError(f"dot input shape mismatch: {a.shape} vs {b.shape}")
        local_sum = float(np.sum(a * b, dtype=np.float64)) if a.size > 0 else 0.0
        return float(allreduce_nd(comm, local_sum, op="sum"))

    @staticmethod
    def norm2(comm: Any, x_local: np.ndarray) -> float:
        """Compute distributed Euclidean L2 norm via ``allreduce('sum')``."""
        return math.sqrt(max(0.0, DistributedReduction.dot(comm, x_local, x_local)))

    @staticmethod
    def max_abs(comm: Any, x_local: np.ndarray) -> float:
        """Compute distributed infinity norm via ``allreduce('max')``."""
        import numpy as np

        x = np.asarray(x_local)
        local_max = float(np.max(np.abs(x))) if x.size > 0 else 0.0
        return float(allreduce_nd(comm, local_max, op="max"))


def allreduce_nd(
    comm: Any,
    data: Any,
    *,
    op: str = "sum",
    verify_shapes: bool = False,
) -> Any:
    """Verified ``allreduce`` collective over any :class:`MPICommAdapter`."""
    return DistributedReduction.allreduce(
        comm, data, op=op, verify_shapes=verify_shapes
    )


def allgather_nd(
    comm: Any,
    data: Any,
    *,
    verify_shapes: bool = False,
) -> list[Any]:
    """Verified ``allgather`` collective over any :class:`MPICommAdapter`."""
    return DistributedReduction.allgather(comm, data, verify_shapes=verify_shapes)


# }}}

