"""Checked 3-queue / 3-stream triple-buffered out-of-core streaming engine.

Generalizes :class:`loopty.pipeline.launches.DoubleBufferedStream` to datasets larger
than device VRAM with:

1. **ISL-checked (or exact interval-verified) chunk & halo partitioning**
   (:func:`partition_chunks`, :func:`verify_partition`, :class:`ChunkSpec`,
   :class:`ChunkPartition`).
2. **Unified 3-stream / 3-queue triple-buffered ring engine**
   (:class:`OutOfCoreStream`, :func:`stream_out_of_core`).
"""

from __future__ import annotations

from .helpers import (
    _as_host_contiguous as _as_host_contiguous,
)
from .helpers import (
    _dedup_events_local as _dedup_events_local,
)
from .helpers import (
    _device_nbytes as _device_nbytes,
)
from .helpers import (
    _event_elapsed_ms as _event_elapsed_ms,
)
from .helpers import (
    _is_array_like as _is_array_like,
)
from .helpers import (
    _is_device_array as _is_device_array,
)
from .helpers import (
    _normalize_backend as _normalize_backend,
)
from .helpers import (
    _normalize_checking_once_local as _normalize_checking_once_local,
)
from .helpers import (
    _normalize_wait_for_local as _normalize_wait_for_local,
)
from .helpers import (
    _shape_nbytes as _shape_nbytes,
)
from .helpers import (
    _spec_tail_nbytes as _spec_tail_nbytes,
)
from .helpers import (
    _tail_nbytes as _tail_nbytes,
)
from .partition import (
    ChunkPartition as ChunkPartition,
)
from .partition import (
    ChunkSpec as ChunkSpec,
)
from .partition import (
    OutOfCoreStats as OutOfCoreStats,
)
from .partition import (
    VRAMBudgetExceeded as VRAMBudgetExceeded,
)
from .partition import (
    _compute_effective_gbs as _compute_effective_gbs,
)
from .partition import (
    _compute_overlap_efficiency as _compute_overlap_efficiency,
)
from .partition import (
    _normalize_halo as _normalize_halo,
)
from .partition import (
    _require_int as _require_int,
)
from .partition import (
    _validate_chunk_bounds as _validate_chunk_bounds,
)
from .partition import (
    _verify_partition_interval as _verify_partition_interval,
)
from .partition import (
    _verify_partition_isl as _verify_partition_isl,
)
from .partition import (
    partition_chunks as partition_chunks,
)
from .partition import (
    verify_partition as verify_partition,
)
from .stream import (
    OutOfCoreStream as OutOfCoreStream,
)
from .stream import (
    stream_out_of_core as stream_out_of_core,
)

__all__ = [
    "ChunkPartition",
    "ChunkSpec",
    "OutOfCoreStats",
    "OutOfCoreStream",
    "VRAMBudgetExceeded",
    "partition_chunks",
    "stream_out_of_core",
    "verify_partition",
]
