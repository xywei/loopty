"""Multi-dimensional (2D/3D/N-D) MPI domain decomposition, halo exchange & collectives.

Phase 2 sibling module to :mod:`loopty.pipeline.mpi`. Provides:

- :class:`CartesianProcessGrid`: 1D/2D/3D/$N$-D Cartesian rank topology with
  neighbor lookup, shift queries, physical boundary flags, and per-axis
  periodicity.
- :class:`DomainDecompositionND` and :func:`verify_partition_nd`: block/brick
  decomposition of an $N$-D domain across a :class:`CartesianProcessGrid` with
  exact ISL-verified proofs of disjointness, full coverage, interior/boundary
  overlap safety, and face/edge/corner ghost completeness.
- :class:`HaloExchangeND` and :func:`overlap_nd_halo`: non-blocking multi-axis
  face/edge/corner halo exchange (``irecv``/``isend``/``waitall``) with
  3-stage interior/boundary latency-hiding overlap over unchanged Loopty
  ``@kernel`` / ``Schedule`` definitions.
- :class:`DistributedReduction`: verified ``allreduce`` (``sum``, ``max``,
  ``min``, ``prod``) and ``allgather`` collectives over any
  :class:`~loopty.pipeline.mpi.MPICommAdapter` (working identically on
  :class:`InProcessMPIComm` and :class:`MPI4PyCommAdapter`).
- :func:`emit_mpi_nd_halo_driver_c`: standalone C99 + ``<mpi.h>`` 2D/3D
  Cartesian halo exchange and ``MPI_Allreduce`` driver emitter.

Strictly lazy: importing :mod:`loopty.pipeline.mpi_nd` imports zero heavy
dependencies (no ``loopy``, ``islpy``, ``pyopencl``, ``lanky``, ``numpy``,
``mpi4py``, ``cupy``, or ``cuda``).
"""

from __future__ import annotations

from loopty.pipeline.mpi import (
    LoopbackMPIComm,
    MPI4PyComm,
)
from loopty.pipeline.mpi_nd.codegen import (
    _c_reduce_combine as _c_reduce_combine,
)
from loopty.pipeline.mpi_nd.codegen import (
    _c_reduce_identity_expr as _c_reduce_identity_expr,
)
from loopty.pipeline.mpi_nd.codegen import (
    _emit_cartesian_2d_c as _emit_cartesian_2d_c,
)
from loopty.pipeline.mpi_nd.codegen import (
    _emit_cartesian_3d_c as _emit_cartesian_3d_c,
)
from loopty.pipeline.mpi_nd.codegen import (
    emit_mpi_nd_halo_driver_c,
)
from loopty.pipeline.mpi_nd.collectives import (
    DistributedReduction,
    allgather_nd,
    allreduce_nd,
)
from loopty.pipeline.mpi_nd.decomposition import (
    DomainDecompositionND,
    verify_partition_nd,
)
from loopty.pipeline.mpi_nd.decomposition import (
    _axis_ghost_segments as _axis_ghost_segments,
)
from loopty.pipeline.mpi_nd.decomposition import (
    _boxes_overlap as _boxes_overlap,
)
from loopty.pipeline.mpi_nd.decomposition import (
    _isl_axis_read_cond as _isl_axis_read_cond,
)
from loopty.pipeline.mpi_nd.decomposition import (
    _isl_box_set as _isl_box_set,
)
from loopty.pipeline.mpi_nd.decomposition import (
    _isl_build_read_relation_nd as _isl_build_read_relation_nd,
)
from loopty.pipeline.mpi_nd.decomposition import (
    _isl_sample_point_nd as _isl_sample_point_nd,
)
from loopty.pipeline.mpi_nd.decomposition import (
    _LocalNDFact as _LocalNDFact,
)
from loopty.pipeline.mpi_nd.decomposition import (
    _make_nd_partition_fact as _make_nd_partition_fact,
)
from loopty.pipeline.mpi_nd.decomposition import (
    _peel_boundary_boxes as _peel_boundary_boxes,
)
from loopty.pipeline.mpi_nd.decomposition import (
    _verify_partition_nd_box_fallback as _verify_partition_nd_box_fallback,
)
from loopty.pipeline.mpi_nd.decomposition import (
    _verify_partition_nd_isl as _verify_partition_nd_isl,
)
from loopty.pipeline.mpi_nd.exchange import (
    HaloExchangeND,
    PendingHaloExchangeND,
    overlap_nd_halo,
)
from loopty.pipeline.mpi_nd.exchange import (
    _pad_non_halo_nd_window as _pad_non_halo_nd_window,
)
from loopty.pipeline.mpi_nd.geometry import (
    BoxND,
    CartesianProcessGrid,
    HaloTransferND,
    LocalCopyND,
    MPIRunStatsND,
    RankSubdomainND,
)
from loopty.pipeline.mpi_nd.geometry import (
    _direction_id as _direction_id,
)
from loopty.pipeline.mpi_nd.geometry import (
    _make_nd_tag as _make_nd_tag,
)
from loopty.pipeline.mpi_nd.geometry import (
    _normalize_dims as _normalize_dims,
)
from loopty.pipeline.mpi_nd.geometry import (
    _normalize_halo_nd as _normalize_halo_nd,
)
from loopty.pipeline.mpi_nd.geometry import (
    _normalize_periodic as _normalize_periodic,
)
from loopty.pipeline.mpi_nd.geometry import (
    _normalize_shape as _normalize_shape,
)
from loopty.pipeline.mpi_nd.geometry import (
    _transfer_kind as _transfer_kind,
)

#: Convenient alias for zero-dependency in-process multi-rank testing.
InProcessMPIComm = LoopbackMPIComm
#: Convenient alias for the real ``mpi4py`` communicator adapter.
MPI4PyCommAdapter = MPI4PyComm

__all__ = [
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
]
