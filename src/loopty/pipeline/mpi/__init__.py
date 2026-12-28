"""Multi-node MPI domain decomposition, halo exchange, and overlap runtime.

Schedules multi-rank MPI domain decomposition, non-blocking ghost/halo
communication (both regular 1D/2D/3D Cartesian slabs and irregular CSR
Morton/tree collars), and collective reductions over unchanged Loopty
``@kernel`` / ``Schedule`` definitions — with ISL statically verifying
bijective rank ownership, safe interior/communication overlap, and
complete boundary ghost coverage.

Imports no ``loopy``, ``islpy``, ``pyopencl``, ``lanky``, ``mpi4py``,
``cuda``, ``cupy``, or ``numpy`` at module import time so ``import loopty``
and ``import loopty.pipeline.mpi`` remain strictly lazy.
"""

from __future__ import annotations

from typing import Any

from loopty.pipeline.mpi.codegen import (
    _c_mpi_datatype as _c_mpi_datatype,
)
from loopty.pipeline.mpi.codegen import (
    _c_mpi_reduce_op as _c_mpi_reduce_op,
)
from loopty.pipeline.mpi.codegen import (
    emit_mpi_halo_driver_c as emit_mpi_halo_driver_c,
)
from loopty.pipeline.mpi.comm import (
    LoopbackFabric as LoopbackFabric,
)
from loopty.pipeline.mpi.comm import (
    LoopbackMPIComm as LoopbackMPIComm,
)
from loopty.pipeline.mpi.comm import (
    MPI4PyComm as MPI4PyComm,
)
from loopty.pipeline.mpi.comm import (
    MPICommAdapter as MPICommAdapter,
)
from loopty.pipeline.mpi.comm import (
    MPIRequest as MPIRequest,
)
from loopty.pipeline.mpi.comm import (
    _complete_halo_exchange_csr as _complete_halo_exchange_csr,
)
from loopty.pipeline.mpi.comm import (
    _LoopbackRecvRequest as _LoopbackRecvRequest,
)
from loopty.pipeline.mpi.comm import (
    _LoopbackSendRequest as _LoopbackSendRequest,
)
from loopty.pipeline.mpi.comm import (
    _MPI4PyRequest as _MPI4PyRequest,
)
from loopty.pipeline.mpi.comm import (
    _post_halo_exchange_csr as _post_halo_exchange_csr,
)
from loopty.pipeline.mpi.comm import (
    _reduce_values as _reduce_values,
)
from loopty.pipeline.mpi.comm import (
    allreduce_mpi as allreduce_mpi,
)
from loopty.pipeline.mpi.comm import (
    auto_comm as auto_comm,
)
from loopty.pipeline.mpi.comm import (
    halo_exchange_csr as halo_exchange_csr,
)
from loopty.pipeline.mpi.comm import (
    is_mpi4py_available as is_mpi4py_available,
)
from loopty.pipeline.mpi.csr import (
    _isl_set_from_ints as _isl_set_from_ints,
)
from loopty.pipeline.mpi.csr import (
    compute_csr_halo_plan as compute_csr_halo_plan,
)
from loopty.pipeline.mpi.csr import (
    verify_csr_halo_plan as verify_csr_halo_plan,
)
from loopty.pipeline.mpi.partition import (
    _find_owner_runs as _find_owner_runs,
)
from loopty.pipeline.mpi.partition import (
    _find_owner_runs_contiguous as _find_owner_runs_contiguous,
)
from loopty.pipeline.mpi.partition import (
    _isl_sample_int as _isl_sample_int,
)
from loopty.pipeline.mpi.partition import (
    _LocalPartitionFact as _LocalPartitionFact,
)
from loopty.pipeline.mpi.partition import (
    _make_ledger_fact as _make_ledger_fact,
)
from loopty.pipeline.mpi.partition import (
    _verify_mpi_partition_interval as _verify_mpi_partition_interval,
)
from loopty.pipeline.mpi.partition import (
    _verify_mpi_partition_isl as _verify_mpi_partition_isl,
)
from loopty.pipeline.mpi.partition import (
    _verify_owned_partition_only as _verify_owned_partition_only,
)
from loopty.pipeline.mpi.partition import (
    compute_halo_regions as compute_halo_regions,
)
from loopty.pipeline.mpi.partition import (
    compute_rank_partition as compute_rank_partition,
)
from loopty.pipeline.mpi.partition import (
    verify_mpi_partition as verify_mpi_partition,
)
from loopty.pipeline.mpi.schedule import (
    DistributedMPISchedule as DistributedMPISchedule,
)
from loopty.pipeline.mpi.schedule import (
    _axis_slice as _axis_slice,
)
from loopty.pipeline.mpi.schedule import (
    _compile_runner as _compile_runner,
)
from loopty.pipeline.mpi.schedule import (
    _infer_output_names as _infer_output_names,
)
from loopty.pipeline.mpi.schedule import (
    _invoke_runner as _invoke_runner,
)
from loopty.pipeline.mpi.schedule import (
    _pad_non_halo_window as _pad_non_halo_window,
)
from loopty.pipeline.mpi.schedule import (
    _reduction_identity as _reduction_identity,
)
from loopty.pipeline.mpi.types import (
    _REDUCE_OPS as _REDUCE_OPS,
)
from loopty.pipeline.mpi.types import (
    _T as _T,
)
from loopty.pipeline.mpi.types import (
    CSRHaloPlan as CSRHaloPlan,
)
from loopty.pipeline.mpi.types import (
    CSRNeighborExchange as CSRNeighborExchange,
)
from loopty.pipeline.mpi.types import (
    CSRRankHalo as CSRRankHalo,
)
from loopty.pipeline.mpi.types import (
    DomainPartition as DomainPartition,
)
from loopty.pipeline.mpi.types import (
    GhostExchange as GhostExchange,
)
from loopty.pipeline.mpi.types import (
    IndexRange as IndexRange,
)
from loopty.pipeline.mpi.types import (
    MPICommError as MPICommError,
)
from loopty.pipeline.mpi.types import (
    MPIPartitionError as MPIPartitionError,
)
from loopty.pipeline.mpi.types import (
    MPIRunStats as MPIRunStats,
)
from loopty.pipeline.mpi.types import (
    RankSubdomain as RankSubdomain,
)
from loopty.pipeline.mpi.types import (
    RecvDescriptor as RecvDescriptor,
)
from loopty.pipeline.mpi.types import (
    SendDescriptor as SendDescriptor,
)
from loopty.pipeline.mpi.types import (
    _compute_overlap_ratio as _compute_overlap_ratio,
)
from loopty.pipeline.mpi.types import (
    _make_halo_tag as _make_halo_tag,
)
from loopty.pipeline.mpi.types import (
    _normalize_halo as _normalize_halo,
)
from loopty.pipeline.mpi.types import (
    _normalize_reduce_op as _normalize_reduce_op,
)
from loopty.pipeline.mpi.types import (
    _require_int as _require_int,
)

__all__ = [
    "CSRHaloPlan",
    "CSRNeighborExchange",
    "CSRRankHalo",
    "DistributedMPISchedule",
    "DomainPartition",
    "GhostExchange",
    "IndexRange",
    "LoopbackFabric",
    "LoopbackMPIComm",
    "MPI4PyComm",
    "MPICommAdapter",
    "MPICommError",
    "MPIPartitionError",
    "MPIRequest",
    "MPIRunStats",
    "RankSubdomain",
    "RecvDescriptor",
    "SendDescriptor",
    "allreduce_mpi",
    "auto_comm",
    "compute_csr_halo_plan",
    "compute_halo_regions",
    "compute_rank_partition",
    "emit_mpi_halo_driver_c",
    "halo_exchange_csr",
    "is_mpi4py_available",
    "verify_csr_halo_plan",
    "verify_mpi_partition",
]


_MPI_ND_REEXPORTS = frozenset(
    {
        "BoxND",
        "CartesianProcessGrid",
        "DistributedReduction",
        "DomainDecompositionND",
        "HaloExchangeND",
        "HaloTransferND",
        "InProcessMPIComm",
        "LocalCopyND",
        "MPI4PyCommAdapter",
        "MPIRunStatsND",
        "PendingHaloExchangeND",
        "RankSubdomainND",
        "allgather_nd",
        "allreduce_nd",
        "emit_mpi_nd_halo_driver_c",
        "overlap_nd_halo",
        "verify_partition_nd",
    }
)

def __getattr__(name: str) -> Any:
    if name in _MPI_ND_REEXPORTS:
        import importlib

        mod = importlib.import_module("loopty.pipeline.mpi_nd")
        value = getattr(mod, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
