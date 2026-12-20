"""Out-of-core 3-queue triple-buffered ring streaming engine for Loopty.

Generalizes :class:`loopty.launches.DoubleBufferedStream` to datasets larger
than device VRAM (e.g. ``2B–100B+`` DOF FMM, DMK, stencil, and ML workloads)
using a fixed-VRAM ring arena and a 3-stage asynchronous pipeline:

    H2D (queue 0)  ‖  Compute (queue 1)  ‖  D2H (queue 2)

This module sits in core :mod:`loopty` with zero top-level imports of
``loopy``, ``islpy``, ``pyopencl``, ``lanky``, ``cuda``, ``cupy``, or ``numpy``
so importing :mod:`loopty` stays lazy.

Public surface:
- :class:`ChunkSpec`: immutable chunk specification with owned output range
  ``[write_start, write_end)``, contiguous read window ``[read_start, read_end)``,
  and optional explicit ``halo_indices``.
- :class:`ChunkPartition`: verified sequence of :class:`ChunkSpec` objects paired
  with its :class:`lanky.ledger.Fact` (``kind="out-of-core-partition"``,
  ``Status.DECIDED``).
- :func:`partition_chunks`: partition ``[0, total_size)`` into chunks with
  optional interval or index halos and verify exact disjointness + full coverage.
- :func:`verify_partition`: formally verify disjointness + full coverage of
  chunk output write ranges via ISL (``islpy`` with exact interval fallback) so
  concurrent D2H writes can never race.
- :class:`OutOfCoreStats`: Roofline latency-hiding telemetry.
- :class:`VRAMBudgetExceeded`: raised before allocation if the ring arena would
  exceed ``max_vram_bytes``.
- :class:`OutOfCoreStream`: reusable 3-queue/3-stream fixed-VRAM ring executor
  supporting OpenCL, CUDA, and deterministic CPU/NumPy execution.
- :func:`stream_out_of_core`: one-shot convenience wrapper around
  :class:`OutOfCoreStream`.
"""

from __future__ import annotations

import inspect
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, overload

if TYPE_CHECKING:
    import numpy as np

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


def _require_int(value: Any, name: str, *, minimum: int | None = None) -> int:
    """Validate that ``value`` is a non-bool integer (optionally ``>= minimum``)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


class VRAMBudgetExceeded(MemoryError, ValueError):
    """Raised when the fixed-VRAM ring arena would exceed ``max_vram_bytes``."""


@dataclass(frozen=True)
class ChunkSpec:
    """Specification for one out-of-core chunk along a 1D/Morton domain.

    Attributes
    ----------
    chunk_id:
        0-based sequential chunk identifier.
    write_start:
        Inclusive start of the owned output range ``[write_start, write_end)``.
    write_end:
        Exclusive end of the owned output range.
    read_start:
        Inclusive start of the contiguous read window ``[read_start, read_end)``.
        Defaults to ``write_start`` when omitted.
    read_end:
        Exclusive end of the contiguous read window.
        Defaults to ``write_end`` when omitted.
    halo_indices:
        Optional explicit global gather indices for non-contiguous / irregular
        halos (e.g. Morton / octree neighbor lists).
    """

    chunk_id: int
    write_start: int
    write_end: int
    read_start: int | None = None
    read_end: int | None = None
    halo_indices: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        cid = _require_int(self.chunk_id, "chunk_id", minimum=0)
        ws = _require_int(self.write_start, "write_start", minimum=0)
        we = _require_int(self.write_end, "write_end", minimum=0)
        rs = ws if self.read_start is None else _require_int(
            self.read_start, "read_start", minimum=0
        )
        re = we if self.read_end is None else _require_int(
            self.read_end, "read_end", minimum=0
        )
        if ws >= we:
            raise ValueError(
                f"chunk {cid}: empty or inverted write range [{ws}, {we})"
            )
        if rs > ws or re < we:
            raise ValueError(
                f"chunk {cid}: read window [{rs}, {re}) must contain "
                f"write range [{ws}, {we})"
            )
        object.__setattr__(self, "chunk_id", cid)
        object.__setattr__(self, "write_start", ws)
        object.__setattr__(self, "write_end", we)
        object.__setattr__(self, "read_start", rs)
        object.__setattr__(self, "read_end", re)
        if self.halo_indices is not None:
            norm_halo = tuple(
                _require_int(idx, f"chunk {cid} halo_indices", minimum=0)
                for idx in self.halo_indices
            )
            object.__setattr__(self, "halo_indices", norm_halo)

    @property
    def write_slice(self) -> slice:
        return slice(self.write_start, self.write_end)

    @property
    def read_slice(self) -> slice:
        assert self.read_start is not None and self.read_end is not None
        return slice(self.read_start, self.read_end)

    @property
    def write_len(self) -> int:
        return self.write_end - self.write_start

    @property
    def read_len(self) -> int:
        assert self.read_start is not None and self.read_end is not None
        return self.read_end - self.read_start

    @property
    def left_halo(self) -> int:
        assert self.read_start is not None
        return self.write_start - self.read_start

    @property
    def right_halo(self) -> int:
        assert self.read_end is not None
        return self.read_end - self.write_end

    @property
    def write_offset(self) -> int:
        """Local start offset of the owned write range inside ``read_slice``."""
        return self.left_halo


@dataclass(frozen=True)
class ChunkPartition(Sequence[ChunkSpec]):
    """Verified chunk partition paired with its ledger proof ``fact``."""

    chunks: tuple[ChunkSpec, ...]
    total_size: int
    fact: Any

    @overload
    def __getitem__(self, index: int) -> ChunkSpec: ...

    @overload
    def __getitem__(self, index: slice) -> tuple[ChunkSpec, ...]: ...

    def __getitem__(self, index: int | slice) -> ChunkSpec | tuple[ChunkSpec, ...]:
        return self.chunks[index]

    def __len__(self) -> int:
        return len(self.chunks)

    def __iter__(self) -> Iterator[ChunkSpec]:
        return iter(self.chunks)

    @property
    def verifier(self) -> str:
        """Backend that proved this partition (``'isl'`` or ``'interval_arithmetic'``).
        """
        prov = getattr(self.fact, "provenance", {})
        return str(prov.get("verifier", getattr(self.fact, "decided_by", "unknown")))


@dataclass(frozen=True)
class OutOfCoreStats:
    """Roofline latency-hiding telemetry from an out-of-core streaming run."""

    total_h2d_bytes: int
    total_d2h_bytes: int
    peak_vram_bytes: int
    n_chunks: int
    wall_ms: float
    achieved_effective_gbs: float
    overlap_efficiency: float
    ring_depth: int = 3
    backend: str = "cpu"
    h2d_ms: float = 0.0
    compute_ms: float = 0.0
    d2h_ms: float = 0.0
    partition_fact: Any = None


def _compute_overlap_efficiency(
    wall_ms: float,
    h2d_ms: float,
    compute_ms: float,
    d2h_ms: float,
    ring_depth: int,
) -> float:
    """Fraction of hideable stage latency actually overlapped in ``[0.0, 1.0]``."""
    if wall_ms <= 0.0 or ring_depth <= 1:
        return 0.0
    serial_ms = h2d_ms + compute_ms + d2h_ms
    ideal_ms = max(h2d_ms, compute_ms, d2h_ms)
    hideable_ms = serial_ms - ideal_ms
    if hideable_ms <= 0.0:
        return 0.0
    hidden_ms = max(0.0, serial_ms - wall_ms)
    return min(1.0, hidden_ms / hideable_ms)


def _compute_effective_gbs(
    total_h2d_bytes: int, total_d2h_bytes: int, wall_ms: float
) -> float:
    """Achieved aggregate H2D+D2H transfer throughput in SI GB/s."""
    total_bytes = total_h2d_bytes + total_d2h_bytes
    if wall_ms <= 0.0 or total_bytes <= 0:
        return 0.0
    return total_bytes / (wall_ms * 1e6)


# {{{ Checked chunk & halo partitioning (ISL + exact interval fallback)


def _verify_partition_isl(
    chunks: tuple[ChunkSpec, ...],
    total_size: int,
) -> None:
    """Prove exact disjointness & full coverage of ``[0, total_size)`` using ISL."""
    import islpy as isl

    if total_size == 0:
        if chunks:
            raise ValueError(
                f"expected 0 chunks for empty domain [0, 0), got {len(chunks)}"
            )
        return

    domain = isl.Set(f"{{ [x] : 0 <= x < {total_size} }}")
    covered = isl.Set.empty(domain.space)

    # Sorting intervals before unioning keeps covered.coalesce() to a single
    # BasicSet (O(k) total) while preserving symmetry of disjointness & coverage.
    ordered = sorted(chunks, key=lambda c: (c.write_start, c.write_end, c.chunk_id))

    for chunk in ordered:
        rs = chunk.read_start
        re = chunk.read_end
        assert rs is not None and re is not None
        if rs < 0 or re > total_size:
            raise ValueError(
                f"chunk {chunk.chunk_id}: read window [{rs}, {re}) exceeds "
                f"domain [0, {total_size})"
            )
        if chunk.halo_indices is not None:
            for idx in chunk.halo_indices:
                if idx < 0 or idx >= total_size:
                    raise ValueError(
                        f"chunk {chunk.chunk_id}: halo index {idx} out of "
                        f"domain [0, {total_size})"
                    )

        chunk_set = isl.Set(
            f"{{ [x] : {chunk.write_start} <= x < {chunk.write_end} }}"
        )
        if not chunk_set.is_subset(domain):
            raise ValueError(
                f"chunk {chunk.chunk_id}: write range "
                f"[{chunk.write_start}, {chunk.write_end}) exceeds "
                f"domain [0, {total_size})"
            )

        overlap = covered.intersect(chunk_set)
        if not overlap.is_empty():
            pt = overlap.sample_point()
            witness = int(pt.get_coordinate_val(isl.dim_type.set, 0).to_python())
            other_cid = next(
                (
                    c.chunk_id
                    for c in ordered
                    if c is not chunk and c.write_start <= witness < c.write_end
                ),
                None,
            )
            pair = (
                f"chunks {other_cid} and {chunk.chunk_id}"
                if other_cid is not None
                else f"chunk {chunk.chunk_id}"
            )
            raise ValueError(
                f"overlapping output write ranges between {pair}: "
                f"concurrent D2H write hazard at index {witness}"
            )

        covered = covered.union(chunk_set).coalesce()

    if not covered.is_equal(domain):
        missing = domain.subtract(covered)
        if not missing.is_empty():
            pt = missing.sample_point()
            witness = int(pt.get_coordinate_val(isl.dim_type.set, 0).to_python())
            raise ValueError(
                f"chunk write ranges do not cover [0, {total_size}): "
                f"uncovered index witness {witness}"
            )
        extra = covered.subtract(domain)
        pt = extra.sample_point()
        witness = int(pt.get_coordinate_val(isl.dim_type.set, 0).to_python())
        raise ValueError(
            f"chunk write ranges extend beyond [0, {total_size}): "
            f"out-of-bounds witness {witness}"
        )


def _verify_partition_interval(
    chunks: tuple[ChunkSpec, ...],
    total_size: int,
) -> None:
    """Exact integer interval fallback proving disjointness & full coverage."""
    if total_size == 0:
        if chunks:
            raise ValueError(
                f"expected 0 chunks for empty domain [0, 0), got {len(chunks)}"
            )
        return
    if not chunks:
        raise ValueError(
            f"chunk write ranges do not cover [0, {total_size}): "
            "uncovered index witness 0"
        )

    ordered = sorted(chunks, key=lambda c: (c.write_start, c.write_end, c.chunk_id))
    cursor = 0
    prev_cid: int | None = None

    for chunk in ordered:
        rs = chunk.read_start
        re = chunk.read_end
        assert rs is not None and re is not None
        if rs < 0 or re > total_size:
            raise ValueError(
                f"chunk {chunk.chunk_id}: read window [{rs}, {re}) exceeds "
                f"domain [0, {total_size})"
            )
        if chunk.halo_indices is not None:
            for idx in chunk.halo_indices:
                if idx < 0 or idx >= total_size:
                    raise ValueError(
                        f"chunk {chunk.chunk_id}: halo index {idx} out of "
                        f"domain [0, {total_size})"
                    )
        if chunk.write_start < 0 or chunk.write_end > total_size:
            raise ValueError(
                f"chunk {chunk.chunk_id}: write range "
                f"[{chunk.write_start}, {chunk.write_end}) exceeds "
                f"domain [0, {total_size})"
            )
        if chunk.write_start < cursor:
            pair = (
                f"chunks {prev_cid} and {chunk.chunk_id}"
                if prev_cid is not None
                else f"chunk {chunk.chunk_id}"
            )
            raise ValueError(
                f"overlapping output write ranges between {pair}: "
                f"concurrent D2H write hazard at index {chunk.write_start}"
            )
        if chunk.write_start > cursor:
            raise ValueError(
                f"chunk write ranges do not cover [0, {total_size}): "
                f"uncovered index witness {cursor}"
            )
        cursor = chunk.write_end
        prev_cid = chunk.chunk_id

    if cursor != total_size:
        raise ValueError(
            f"chunk write ranges do not cover [0, {total_size}): "
            f"uncovered index witness {cursor}"
        )


def verify_partition(
    chunks: Sequence[ChunkSpec],
    total_size: int,
    *,
    owner: str = "out_of_core",
    use_isl: bool = True,
) -> Any:
    """Verify exact disjointness & full coverage of ``chunks`` over ``[0, total_size)``.

    Uses ISL (``islpy``) when available and ``use_isl=True``, falling back to
    exact integer interval arithmetic otherwise. Raises :class:`ValueError`
    with a concrete index witness if any two chunks overlap on output writes,
    leave an uncovered gap, or exceed ``[0, total_size)``.

    Returns a :class:`lanky.ledger.Fact` with ``kind="out-of-core-partition"``
    and ``status=Status.DECIDED``.
    """
    from lanky.ledger import Fact, Status, fact_id

    n = _require_int(total_size, "total_size", minimum=0)
    chunk_tuple = tuple(chunks)
    for idx, item in enumerate(chunk_tuple):
        if not isinstance(item, ChunkSpec):
            raise TypeError(
                f"chunks[{idx}] must be a ChunkSpec, got {type(item).__name__}"
            )

    used_isl = False
    if use_isl:
        try:
            import islpy  # noqa: F401
        except ImportError:
            used_isl = False
        else:
            used_isl = True

    if used_isl:
        _verify_partition_isl(chunk_tuple, n)
    else:
        _verify_partition_interval(chunk_tuple, n)

    verifier = "isl" if used_isl else "interval_arithmetic"
    return Fact(
        id=fact_id(
            "out-of-core-partition",
            owner,
            detail=f"N={n}:chunks={len(chunk_tuple)}",
        ),
        kind="out-of-core-partition",
        statement=(
            f"{owner}: {len(chunk_tuple)} chunk write range(s) form an exact "
            f"disjoint partition of [0, {n}) (race-free D2H)"
        ),
        term=None,
        status=Status.DECIDED,
        decided_by=verifier,
        provenance={
            "total_size": n,
            "n_chunks": len(chunk_tuple),
            "verifier": verifier,
            "disjoint": True,
            "full_coverage": True,
            "max_write_len": max((c.write_len for c in chunk_tuple), default=0),
            "max_read_len": max((c.read_len for c in chunk_tuple), default=0),
            "has_halos": any(
                c.left_halo > 0 or c.right_halo > 0 or bool(c.halo_indices)
                for c in chunk_tuple
            ),
        },
        owner=owner,
    )


def _normalize_halo(halo: int | tuple[int, int]) -> tuple[int, int]:
    if isinstance(halo, tuple):
        if len(halo) != 2:
            raise ValueError(f"halo tuple must have length 2, got {len(halo)}")
        return (
            _require_int(halo[0], "halo[0]", minimum=0),
            _require_int(halo[1], "halo[1]", minimum=0),
        )
    h = _require_int(halo, "halo", minimum=0)
    return (h, h)


def partition_chunks(
    total_size: int,
    *,
    chunk_size: int | None = None,
    chunk_ranges: Sequence[tuple[int, int]] | None = None,
    halo: int | tuple[int, int] = 0,
    halo_indices: Sequence[Sequence[int]]
    | Callable[[int, int, int], Sequence[int]]
    | None = None,
    max_vram_bytes: int | None = None,
    bytes_per_element: int | None = None,
    input_bytes_per_element: int | None = None,
    output_bytes_per_element: int | None = None,
    ring_depth: int = 3,
    fixed_vram_bytes: int = 0,
    owner: str = "out_of_core",
    use_isl: bool = True,
) -> ChunkPartition:
    """Partition ``[0, total_size)`` into verified disjoint write chunks with halos.

    Supports:
    - Fixed ``chunk_size``,
    - Irregular ``chunk_ranges`` (e.g. Morton / octree leaf boundaries),
    - Automatic VRAM-bounded chunk sizing from ``max_vram_bytes``,
      ``bytes_per_element`` (or separate ``input_bytes_per_element`` +
      ``output_bytes_per_element``), ``halo``, and ``ring_depth``,
    - Symmetric or asymmetric contiguous halos via ``halo``,
    - Explicit irregular gather halos via ``halo_indices``.

    Verifies exact disjointness and full coverage of output write ranges via
    :func:`verify_partition` (ISL when available, exact interval fallback) and
    returns a :class:`ChunkPartition` holding both ``chunks`` and the
    ``Status.DECIDED`` ledger ``fact``.
    """
    n = _require_int(total_size, "total_size", minimum=0)
    left_h, right_h = _normalize_halo(halo)
    depth = _require_int(ring_depth, "ring_depth", minimum=1)
    fixed_bytes = _require_int(fixed_vram_bytes, "fixed_vram_bytes", minimum=0)

    if chunk_size is not None and chunk_ranges is not None:
        raise ValueError("pass either chunk_size or chunk_ranges, not both")

    if n == 0:
        if chunk_ranges is not None and len(chunk_ranges) > 0:
            raise ValueError(
                f"expected 0 chunk_ranges for empty domain [0, 0), "
                f"got {len(chunk_ranges)}"
            )
        fact = verify_partition((), 0, owner=owner, use_isl=use_isl)
        return ChunkPartition(chunks=(), total_size=0, fact=fact)

    ranges: list[tuple[int, int]]
    if chunk_ranges is not None:
        ranges = []
        for idx, pair in enumerate(chunk_ranges):
            if not isinstance(pair, tuple | list) or len(pair) != 2:
                raise TypeError(
                    f"chunk_ranges[{idx}] must be a (start, end) pair, got {pair!r}"
                )
            ws = _require_int(pair[0], f"chunk_ranges[{idx}][0]", minimum=0)
            we = _require_int(pair[1], f"chunk_ranges[{idx}][1]", minimum=0)
            ranges.append((ws, we))
    else:
        resolved_chunk_size: int
        if chunk_size is not None:
            resolved_chunk_size = _require_int(chunk_size, "chunk_size", minimum=1)
        elif max_vram_bytes is not None:
            cap = _require_int(max_vram_bytes, "max_vram_bytes", minimum=1)
            in_bpe = (
                _require_int(
                    input_bytes_per_element, "input_bytes_per_element", minimum=0
                )
                if input_bytes_per_element is not None
                else None
            )
            out_bpe = (
                _require_int(
                    output_bytes_per_element, "output_bytes_per_element", minimum=0
                )
                if output_bytes_per_element is not None
                else None
            )
            if in_bpe is None and out_bpe is None:
                if bytes_per_element is None:
                    raise ValueError(
                        "auto-sizing chunks from max_vram_bytes requires "
                        "bytes_per_element (or input/output_bytes_per_element)"
                    )
                total_bpe = _require_int(
                    bytes_per_element, "bytes_per_element", minimum=1
                )
                in_bpe = total_bpe
                out_bpe = 0
            else:
                in_bpe = in_bpe or 0
                out_bpe = out_bpe or 0
                if in_bpe + out_bpe <= 0:
                    raise ValueError(
                        "input_bytes_per_element + output_bytes_per_element "
                        "must be > 0"
                    )
            usable = cap - fixed_bytes
            slot_budget = usable // depth
            halo_overhead = (left_h + right_h) * in_bpe
            denom = in_bpe + out_bpe
            if slot_budget <= halo_overhead or (slot_budget - halo_overhead) < denom:
                raise VRAMBudgetExceeded(
                    f"max_vram_bytes={cap} (fixed={fixed_bytes}, "
                    f"ring_depth={depth}, slot_budget={slot_budget}) is too "
                    f"small for even 1 element with halo=({left_h}, {right_h}) "
                    f"and bytes_per_element=({in_bpe} in, {out_bpe} out)"
                )
            resolved_chunk_size = min(n, (slot_budget - halo_overhead) // denom)
        else:
            resolved_chunk_size = n

        ranges = [
            (start, min(n, start + resolved_chunk_size))
            for start in range(0, n, resolved_chunk_size)
        ]

    halo_seq: Sequence[Sequence[int]] | None = None
    halo_fn: Callable[[int, int, int], Sequence[int]] | None = None
    if halo_indices is not None:
        if callable(halo_indices):
            halo_fn = halo_indices
        else:
            halo_seq = halo_indices
            if len(halo_seq) != len(ranges):
                raise ValueError(
                    f"halo_indices length ({len(halo_seq)}) must match "
                    f"number of chunks ({len(ranges)})"
                )

    specs: list[ChunkSpec] = []
    for cid, (ws, we) in enumerate(ranges):
        rs = max(0, ws - left_h)
        re = min(n, we + right_h)
        if halo_fn is not None:
            h_idx: tuple[int, ...] | None = tuple(halo_fn(cid, ws, we))
        elif halo_seq is not None:
            h_idx = tuple(halo_seq[cid])
        else:
            h_idx = None
        specs.append(
            ChunkSpec(
                chunk_id=cid,
                write_start=ws,
                write_end=we,
                read_start=rs,
                read_end=re,
                halo_indices=h_idx,
            )
        )

    chunk_tuple = tuple(specs)
    fact = verify_partition(chunk_tuple, n, owner=owner, use_isl=use_isl)
    return ChunkPartition(chunks=chunk_tuple, total_size=n, fact=fact)


# }}}


# {{{ Helpers for arrays, dtypes, and backend detection


def _is_array_like(value: Any) -> bool:
    """Return True if ``value`` looks like a host array/memmap or Loopty ``Arr``."""
    import numpy as np

    if isinstance(value, np.ndarray):
        return True
    return (
        hasattr(value, "shape")
        and hasattr(value, "dtype")
        and hasattr(value, "__getitem__")
        and not _is_device_array(value)
    )


def _is_device_array(value: Any) -> bool:
    """Return True if ``value`` is a PyOpenCL or CUDA device array/buffer."""
    mod = type(value).__module__.split(".", 1)[0]
    if mod in ("pyopencl", "cupy"):
        return True
    if hasattr(value, "__cuda_array_interface__"):
        return True
    if hasattr(value, "context") and hasattr(value, "size") and hasattr(value, "flags"):
        return True
    return False


def _device_nbytes(value: Any) -> int:
    """Best-effort byte size of a resident device array/buffer."""
    if not _is_device_array(value):
        return 0
    if hasattr(value, "nbytes"):
        return int(value.nbytes)
    if hasattr(value, "size") and isinstance(value.size, int):
        return int(value.size)
    return 0


def _as_host_contiguous(value: Any) -> np.ndarray:
    """Convert host array/memmap slice or ``loopty.Arr`` to a C-contiguous ndarray."""
    import numpy as np

    if hasattr(value, "numpy") and callable(value.numpy) and not isinstance(
        value, np.ndarray
    ):
        value = value.numpy()
    arr = np.asarray(value)
    if arr.flags.c_contiguous:
        return arr
    return np.ascontiguousarray(arr)


def _tail_nbytes(shape: tuple[int, ...], dtype: Any) -> int:
    """Byte size of a single element along axis 0 for an array of ``shape``."""
    import numpy as np

    dt = np.dtype(dtype)
    elem_count = 1
    for dim in shape[1:]:
        elem_count *= int(dim)
    return elem_count * dt.itemsize


def _spec_tail_nbytes(tail_shape: tuple[int, ...], dtype: Any) -> int:
    import numpy as np

    dt = np.dtype(dtype)
    elem_count = 1
    for dim in tail_shape:
        elem_count *= int(dim)
    return elem_count * dt.itemsize


def _normalize_backend(
    backend: str | None,
    runner: Any,
    queue: Any,
    h2d_queue: Any,
    d2h_queue: Any,
    compute_stream: Any,
    h2d_stream: Any,
    d2h_stream: Any,
) -> str:
    if backend is not None:
        key = backend.strip().lower()
        if key in ("cpu", "numpy"):
            return "cpu"
        if key in ("opencl", "cl"):
            return "opencl"
        if key == "cuda":
            return "cuda"
        raise ValueError(
            f"unknown out-of-core backend {backend!r}; "
            "expected 'cpu', 'opencl', or 'cuda'"
        )
    if queue is not None or h2d_queue is not None or d2h_queue is not None:
        return "opencl"
    if (
        compute_stream is not None
        or h2d_stream is not None
        or d2h_stream is not None
    ):
        return "cuda"
    target = getattr(runner, "target", None)
    if target == "opencl":
        return "opencl"
    if target == "cuda":
        return "cuda"
    return "cpu"


def _event_elapsed_ms(ev: Any) -> float | None:
    """Extract profiling duration in milliseconds from an OpenCL event if available."""
    if ev is None:
        return None
    try:
        prof = ev.profile
        start = prof.start
        end = prof.end
        if end >= start:
            return float(end - start) * 1e-6
    except Exception:  # noqa: BLE001
        return None
    return None


def _dedup_events_local(events: Sequence[Any]) -> list[Any]:
    seen: set[int] = set()
    out: list[Any] = []
    for ev in events:
        if ev is None:
            continue
        eid = id(ev)
        if eid not in seen:
            seen.add(eid)
            out.append(ev)
    return out


def _normalize_wait_for_local(wait_for: Any) -> list[Any]:
    if wait_for is None:
        return []
    if isinstance(wait_for, list | tuple | set | frozenset):
        return [ev for ev in wait_for if ev is not None]
    return [wait_for]


def _normalize_checking_once_local(checking_once: Any) -> tuple[str, ...]:
    if not checking_once:
        return ()
    if isinstance(checking_once, str):
        return (checking_once,)
    return tuple(checking_once)


# }}}


# {{{ OutOfCoreStream: 3-queue / 3-stream triple-buffered ring engine


class OutOfCoreStream:
    """General-purpose 3-queue (``H2D ‖ Compute ‖ D2H``) out-of-core streaming engine.

    Maintains a fixed-VRAM ring arena of ``ring_depth`` (default ``3``) reusable
    input and output device slots sized to the maximum chunk (+ halo) byte size,
    enforcing a strict ``max_vram_bytes`` cap regardless of total dataset size.

    Supports three execution backends:
    - ``"opencl"``: 3 independent ``cl.CommandQueue``s (``h2d_queue``,
      ``compute_queue``, ``d2h_queue``) with exact event-DAG chaining:
      * ``H2D[c]`` waits on ``Compute[c - R]`` (slot input reuse),
      * ``Compute[c]`` waits on ``[H2D[c], D2H[c - R]]`` (plus
        ``Compute[c - 1]`` when ``serialize_compute=True``),
      * ``D2H[c]`` waits on ``Compute[c]``.
    - ``"cuda"``: 3 independent CUDA streams (``h2d_stream``, ``compute_stream``,
      ``d2h_stream``) via ``cupy`` or ``cuda.core`` with the same event DAG.
    - ``"cpu"``: deterministic NumPy/host ring executor enforcing identical
      fixed-slot memory bounds and supporting Loopty C schedules/compiled
      kernels as well as plain Python callables.
    """

    def __init__(
        self,
        runner: Any,
        *,
        backend: str | None = None,
        queue: Any = None,
        h2d_queue: Any = None,
        d2h_queue: Any = None,
        device: Any = 0,
        h2d_stream: Any = None,
        compute_stream: Any = None,
        d2h_stream: Any = None,
        ring_depth: int = 3,
        max_vram_bytes: int | None = None,
        pinned: bool = False,
        checking_once: Any = (),
        profile: bool = False,
        serialize_compute: bool = True,
    ) -> None:
        self._ring_depth = _require_int(ring_depth, "ring_depth", minimum=1)
        self._max_vram_bytes = (
            _require_int(max_vram_bytes, "max_vram_bytes", minimum=1)
            if max_vram_bytes is not None
            else None
        )
        self._pinned = bool(pinned)
        self._profile = bool(profile)
        self._serialize_compute = bool(serialize_compute)
        self._checking_once = _normalize_checking_once_local(checking_once)
        self._runner = runner
        self._backend = _normalize_backend(
            backend,
            runner,
            queue,
            h2d_queue,
            d2h_queue,
            compute_stream,
            h2d_stream,
            d2h_stream,
        )

        # OpenCL queue handles
        self._context: Any = None
        self._device: Any = device
        self._compute_queue: Any = None
        self._h2d_queue: Any = None
        self._d2h_queue: Any = None
        self._supports_checking_once = False
        self._supports_auto_events = False

        # CUDA stream handles
        self._cuda_compute_stream: Any = None
        self._cuda_h2d_stream: Any = None
        self._cuda_d2h_stream: Any = None
        self._cuda_compiled: Any = None

        # Ring arena storage
        self._in_slots: dict[str, list[Any]] = {}
        self._in_nbytes: dict[str, int] = {}
        self._out_slots: dict[str, list[Any]] = {}
        self._out_nbytes: dict[str, int] = {}
        self._pinned_in: dict[str, list[tuple[Any, Any]]] = {}
        self._pinned_out: dict[str, list[tuple[Any, Any]]] = {}
        self._in_flight_h2d_refs: list[list[Any]] = [
            [] for _ in range(self._ring_depth)
        ]
        self._in_flight_d2h_refs: list[list[Any]] = [
            [] for _ in range(self._ring_depth)
        ]

        # Telemetry / last-run records
        self._last_event: Any = None
        self._last_stats: OutOfCoreStats | None = None
        self._partition_fact: Any = None

        if self._backend == "opencl":
            self._init_opencl(runner, queue, h2d_queue, d2h_queue)
        elif self._backend == "cuda":
            self._init_cuda(runner, device, h2d_stream, compute_stream, d2h_stream)
        else:
            self._init_cpu(runner)

    def _init_cpu(self, runner: Any) -> None:
        if not callable(runner) and not (
            hasattr(runner, "launch") and callable(runner.launch)
        ):
            raise TypeError(
                "OutOfCoreStream(backend='cpu') expects a callable, Schedule, "
                f"or Compiled runner, got {type(runner).__name__}"
            )

    def _init_opencl(
        self,
        runner: Any,
        queue: Any,
        h2d_queue: Any,
        d2h_queue: Any,
    ) -> None:
        if not (hasattr(runner, "launch") and callable(runner.launch)):
            raise TypeError(
                "OutOfCoreStream(backend='opencl') expects a Schedule, LaunchPlan, "
                "or Compiled runner with a .launch() method, got "
                f"{type(runner).__name__}"
            )
        if queue is None:
            raise TypeError(
                "OutOfCoreStream(backend='opencl') requires a pyopencl.CommandQueue "
                "or pyopencl.Context via queue="
            )

        # Accept either a CommandQueue (has .context and .device) or a Context.
        if hasattr(queue, "context") and hasattr(queue, "device"):
            self._compute_queue = queue
            self._context = queue.context
            self._device = queue.device
        elif hasattr(queue, "devices"):
            import pyopencl as cl

            self._context = queue
            self._device = queue.devices[0]
            props = (
                cl.command_queue_properties.PROFILING_ENABLE if self._profile else 0
            )
            self._compute_queue = cl.CommandQueue(
                self._context, device=self._device, properties=props
            )
        else:
            raise TypeError(
                "OutOfCoreStream(backend='opencl') expects a pyopencl.CommandQueue "
                f"or pyopencl.Context, got {type(queue).__name__}"
            )

        self._h2d_queue = self._resolve_aux_opencl_queue(h2d_queue, "h2d_queue")
        self._d2h_queue = self._resolve_aux_opencl_queue(d2h_queue, "d2h_queue")

        try:
            sig = inspect.signature(runner.launch)
            params = sig.parameters
            has_varkw = any(
                p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
            )
            self._supports_checking_once = has_varkw or "checking_once" in params
            self._supports_auto_events = has_varkw or "auto_events" in params
        except (TypeError, ValueError):
            self._supports_checking_once = True
            self._supports_auto_events = True

    def _resolve_aux_opencl_queue(self, aux_queue: Any, label: str) -> Any:
        if aux_queue is not None:
            q_ctx = getattr(aux_queue, "context", None)
            if q_ctx is None or q_ctx != self._context:
                raise TypeError(
                    f"{label} must belong to the same OpenCL context as queue"
                )
            return aux_queue
        if self._ring_depth == 1:
            return self._compute_queue
        return self._create_opencl_queue()

    def _create_opencl_queue(self) -> Any:
        import pyopencl as cl

        props = cl.command_queue_properties.PROFILING_ENABLE if self._profile else 0
        return cl.CommandQueue(self._context, device=self._device, properties=props)

    def _init_cuda(
        self,
        runner: Any,
        device: Any,
        h2d_stream: Any,
        compute_stream: Any,
        d2h_stream: Any,
    ) -> None:
        if not callable(runner) and not (
            hasattr(runner, "compiled") and callable(runner.compiled)
        ):
            raise TypeError(
                "OutOfCoreStream(backend='cuda') expects a callable CUDA kernel "
                f"or target='cuda' Schedule, got {type(runner).__name__}"
            )
        self._device = device if isinstance(device, int) else 0
        self._cuda_h2d_stream = h2d_stream
        self._cuda_compute_stream = compute_stream
        self._cuda_d2h_stream = d2h_stream

    # {{{ Public properties

    @property
    def backend(self) -> str:
        return self._backend

    @property
    def ring_depth(self) -> int:
        return self._ring_depth

    @property
    def max_vram_bytes(self) -> int | None:
        return self._max_vram_bytes

    @property
    def pinned(self) -> bool:
        return self._pinned

    @property
    def queue(self) -> Any:
        """Primary OpenCL compute queue (``None`` on non-OpenCL backends)."""
        return self._compute_queue

    @property
    def compute_queue(self) -> Any:
        return self._compute_queue

    @property
    def h2d_queue(self) -> Any:
        return self._h2d_queue

    @property
    def d2h_queue(self) -> Any:
        return self._d2h_queue

    @property
    def compute_stream(self) -> Any:
        return self._cuda_compute_stream

    @property
    def h2d_stream(self) -> Any:
        return self._cuda_h2d_stream

    @property
    def d2h_stream(self) -> Any:
        return self._cuda_d2h_stream

    @property
    def last_event(self) -> Any:
        return self._last_event

    @property
    def last_stats(self) -> OutOfCoreStats | None:
        return self._last_stats

    @property
    def partition_fact(self) -> Any:
        return self._partition_fact

    @property
    def allocated_slot_bytes(self) -> dict[str, int]:
        """Per-argument single-slot byte capacity currently allocated."""
        out: dict[str, int] = {}
        out.update(self._in_nbytes)
        for name, nbytes in self._out_nbytes.items():
            out[name] = max(out.get(name, 0), nbytes)
        return out

    @property
    def allocated_vram_bytes(self) -> int:
        """Total bytes currently held in the ring arena across all slots."""
        in_total = sum(self._in_nbytes.values()) * self._ring_depth
        out_total = sum(self._out_nbytes.values()) * self._ring_depth
        return in_total + out_total

    # }}}

    # {{{ Budget enforcement & slot arena management

    def _check_vram_budget(
        self,
        in_req: Mapping[str, int],
        out_req: Mapping[str, int],
        fixed_vram_bytes: int,
    ) -> int:
        """Verify total ring arena + fixed VRAM stays ``<= max_vram_bytes``."""
        in_caps = dict(self._in_nbytes)
        for name, needed in in_req.items():
            in_caps[name] = max(in_caps.get(name, 0), max(0, int(needed)))
        out_caps = dict(self._out_nbytes)
        for name, needed in out_req.items():
            out_caps[name] = max(out_caps.get(name, 0), max(0, int(needed)))
        slot_bytes = sum(in_caps.values()) + sum(out_caps.values())
        arena_bytes = slot_bytes * self._ring_depth
        total_bytes = arena_bytes + fixed_vram_bytes
        if self._max_vram_bytes is not None and total_bytes > self._max_vram_bytes:
            raise VRAMBudgetExceeded(
                f"ring arena requires {total_bytes} bytes "
                f"({self._ring_depth} slots x {slot_bytes} bytes/slot + "
                f"{fixed_vram_bytes} fixed bytes), exceeding "
                f"max_vram_bytes={self._max_vram_bytes}"
            )
        return total_bytes

    def _ensure_cpu_slots(
        self,
        in_req: Mapping[str, int],
        out_req: Mapping[str, int],
        fixed_vram_bytes: int,
    ) -> None:
        import numpy as np

        self._check_vram_budget(in_req, out_req, fixed_vram_bytes)
        for name, needed in in_req.items():
            cap = int(needed)
            if self._in_nbytes.get(name, 0) >= cap and name in self._in_slots:
                continue
            alloc = max(1, cap)
            self._in_slots[name] = [
                np.empty(alloc, dtype=np.uint8) for _ in range(self._ring_depth)
            ]
            self._in_nbytes[name] = cap
        for name, needed in out_req.items():
            cap = int(needed)
            if self._out_nbytes.get(name, 0) >= cap and name in self._out_slots:
                continue
            alloc = max(1, cap)
            self._out_slots[name] = [
                np.empty(alloc, dtype=np.uint8) for _ in range(self._ring_depth)
            ]
            self._out_nbytes[name] = cap

    def _ensure_opencl_slots(
        self,
        in_req: Mapping[str, int],
        out_req: Mapping[str, int],
        fixed_vram_bytes: int,
    ) -> None:
        import numpy as np
        import pyopencl as cl

        self._check_vram_budget(in_req, out_req, fixed_vram_bytes)
        for name, needed in in_req.items():
            cap = int(needed)
            if self._in_nbytes.get(name, 0) >= cap and name in self._in_slots:
                continue
            alloc = max(1, cap)
            self._in_slots[name] = [
                cl.Buffer(self._context, cl.mem_flags.READ_ONLY, size=alloc)
                for _ in range(self._ring_depth)
            ]
            self._in_nbytes[name] = cap
            if self._pinned:
                mapped_list: list[tuple[Any, Any]] = []
                for _ in range(self._ring_depth):
                    host_buf = cl.Buffer(
                        self._context,
                        cl.mem_flags.READ_ONLY | cl.mem_flags.ALLOC_HOST_PTR,
                        size=alloc,
                    )
                    mapped, _ev = cl.enqueue_map_buffer(
                        self._h2d_queue,
                        host_buf,
                        cl.map_flags.WRITE,
                        0,
                        (alloc,),
                        np.uint8,
                        is_blocking=True,
                    )
                    mapped_list.append((host_buf, mapped))
                self._pinned_in[name] = mapped_list

        for name, needed in out_req.items():
            cap = int(needed)
            if self._out_nbytes.get(name, 0) >= cap and name in self._out_slots:
                continue
            alloc = max(1, cap)
            self._out_slots[name] = [
                cl.Buffer(self._context, cl.mem_flags.READ_WRITE, size=alloc)
                for _ in range(self._ring_depth)
            ]
            self._out_nbytes[name] = cap
            if self._pinned:
                mapped_list = []
                for _ in range(self._ring_depth):
                    host_buf = cl.Buffer(
                        self._context,
                        cl.mem_flags.WRITE_ONLY | cl.mem_flags.ALLOC_HOST_PTR,
                        size=alloc,
                    )
                    mapped, _ev = cl.enqueue_map_buffer(
                        self._d2h_queue,
                        host_buf,
                        cl.map_flags.READ,
                        0,
                        (alloc,),
                        np.uint8,
                        is_blocking=True,
                    )
                    mapped_list.append((host_buf, mapped))
                self._pinned_out[name] = mapped_list

    def _opencl_make_device_view(
        self, slot_buf: Any, shape: tuple[int, ...], dtype: Any
    ) -> Any:
        import pyopencl.array as cla

        return cla.Array(self._compute_queue, shape=shape, dtype=dtype, data=slot_buf)

    def _opencl_enqueue_h2d(
        self,
        arg_name: str,
        slot_idx: int,
        host_arr: np.ndarray,
        wait_for: list[Any],
        prev_slot_h2d: list[Any],
    ) -> Any:
        import numpy as np
        import pyopencl as cl

        slot_buf = self._in_slots[arg_name][slot_idx]
        if self._pinned:
            if prev_slot_h2d:
                self._opencl_wait_events(prev_slot_h2d)
            _host_buf, mapped = self._pinned_in[arg_name][slot_idx]
            nbytes = host_arr.nbytes
            pinned_slice = mapped[:nbytes]
            np.copyto(pinned_slice, host_arr.view(np.uint8).ravel())
            src = pinned_slice
        else:
            src = host_arr.ravel()
        return cl.enqueue_copy(
            self._h2d_queue,
            slot_buf,
            src,
            is_blocking=False,
            wait_for=wait_for or None,
        )

    def _opencl_enqueue_fill_zero(
        self,
        slot_buf: Any,
        nbytes: int,
        wait_for: list[Any],
    ) -> Any:
        import numpy as np
        import pyopencl as cl

        return cl.enqueue_fill_buffer(
            self._compute_queue,
            slot_buf,
            np.uint8(0),
            0,
            nbytes,
            wait_for=wait_for or None,
        )

    def _opencl_enqueue_d2h(
        self,
        arg_name: str,
        slot_idx: int,
        host_dst: np.ndarray,
        wait_for: list[Any],
    ) -> Any:
        import pyopencl as cl

        slot_buf = self._out_slots[arg_name][slot_idx]
        if self._pinned:
            _host_buf, mapped = self._pinned_out[arg_name][slot_idx]
            dst = mapped[: host_dst.nbytes]
        else:
            dst = host_dst.ravel()
        return cl.enqueue_copy(
            self._d2h_queue,
            dst,
            slot_buf,
            is_blocking=False,
            wait_for=wait_for or None,
        )

    def _opencl_wait_events(self, events: list[Any]) -> None:
        if not events:
            return
        import pyopencl as cl

        cl.wait_for_events(events)

    def _opencl_enqueue_marker(self, wait_for: list[Any]) -> Any:
        import pyopencl as cl

        return cl.enqueue_marker(self._compute_queue, wait_for=wait_for or None)

    # }}}

    # {{{ CUDA backend hooks (3-stream ring via cupy when available)

    def _cuda_init_runtime(self) -> Any:
        """Lazily resolve CUDA stream runtime (``cupy``)."""
        try:
            import cupy as cp
        except ImportError as exc:
            raise ImportError(
                "OutOfCoreStream(backend='cuda') requires CuPy (or custom CUDA "
                "stream hooks) for async 3-stream host<->device ring transfers"
            ) from exc

        cp.cuda.Device(self._device).use()
        if self._cuda_compute_stream is None:
            self._cuda_compute_stream = cp.cuda.Stream(non_blocking=True)
        if self._cuda_h2d_stream is None:
            self._cuda_h2d_stream = (
                self._cuda_compute_stream
                if self._ring_depth == 1
                else cp.cuda.Stream(non_blocking=True)
            )
        if self._cuda_d2h_stream is None:
            self._cuda_d2h_stream = (
                self._cuda_compute_stream
                if self._ring_depth == 1
                else cp.cuda.Stream(non_blocking=True)
            )
        if self._cuda_compiled is None:
            if (
                hasattr(self._runner, "compiled")
                and callable(self._runner.compiled)
                and getattr(self._runner, "target", None) == "cuda"
            ):
                self._cuda_compiled = self._runner.compiled(self._device)
            else:
                self._cuda_compiled = self._runner
        return cp

    def _cuda_ensure_slots(
        self,
        in_req: Mapping[str, int],
        out_req: Mapping[str, int],
        fixed_vram_bytes: int,
    ) -> None:
        import numpy as np

        cp = self._cuda_init_runtime()
        self._check_vram_budget(in_req, out_req, fixed_vram_bytes)
        for name, needed in in_req.items():
            cap = int(needed)
            if self._in_nbytes.get(name, 0) >= cap and name in self._in_slots:
                continue
            alloc = max(1, cap)
            self._in_slots[name] = [
                cp.empty(alloc, dtype=np.uint8) for _ in range(self._ring_depth)
            ]
            self._in_nbytes[name] = cap
        for name, needed in out_req.items():
            cap = int(needed)
            if self._out_nbytes.get(name, 0) >= cap and name in self._out_slots:
                continue
            alloc = max(1, cap)
            self._out_slots[name] = [
                cp.empty(alloc, dtype=np.uint8) for _ in range(self._ring_depth)
            ]
            self._out_nbytes[name] = cap

    def _cuda_make_view(
        self, slot_buf: Any, shape: tuple[int, ...], dtype: Any
    ) -> Any:
        import numpy as np

        dt = np.dtype(dtype)
        nbytes = int(np.prod(shape, dtype=np.int64)) * dt.itemsize
        return slot_buf[:nbytes].view(dt).reshape(shape)

    def _cuda_stream_wait(self, stream: Any, events: list[Any]) -> None:
        for ev in events:
            if ev is not None:
                stream.wait_event(ev)

    def _cuda_record_event(self, stream: Any) -> Any:
        return stream.record()

    def _cuda_sync_event(self, ev: Any) -> None:
        if ev is not None:
            ev.synchronize()

    def _cuda_enqueue_h2d(
        self,
        arg_name: str,
        slot_idx: int,
        host_arr: np.ndarray,
        wait_for: list[Any],
    ) -> Any:
        self._cuda_stream_wait(self._cuda_h2d_stream, wait_for)
        view = self._cuda_make_view(
            self._in_slots[arg_name][slot_idx], host_arr.shape, host_arr.dtype
        )
        view.set(host_arr, stream=self._cuda_h2d_stream)
        return self._cuda_record_event(self._cuda_h2d_stream)

    def _cuda_launch(
        self,
        call_kwargs: dict[str, Any],
        wait_for: list[Any],
        zero_views: list[Any],
    ) -> Any:
        self._cuda_stream_wait(self._cuda_compute_stream, wait_for)
        with self._cuda_compute_stream:
            for v in zero_views:
                if v.size > 0:
                    v.fill(0)
            self._cuda_compiled(**call_kwargs, stream=self._cuda_compute_stream)
        return self._cuda_record_event(self._cuda_compute_stream)

    def _cuda_enqueue_d2h(
        self,
        arg_name: str,
        slot_idx: int,
        host_dst: np.ndarray,
        wait_for: list[Any],
    ) -> Any:
        self._cuda_stream_wait(self._cuda_d2h_stream, wait_for)
        view = self._cuda_make_view(
            self._out_slots[arg_name][slot_idx], host_dst.shape, host_dst.dtype
        )
        view.get(stream=self._cuda_d2h_stream, out=host_dst)
        return self._cuda_record_event(self._cuda_d2h_stream)

    # }}}

    # {{{ Main execution entry point

    def _resolve_plan(
        self,
        chunks: ChunkPartition | Sequence[ChunkSpec] | None,
        total_size: int | None,
        chunk_size: int | None,
        halo: int | tuple[int, int],
        halo_indices: Any,
        inputs: Any,
        outputs: Mapping[str, Any] | None,
        output_specs: Mapping[str, tuple[tuple[int, ...], Any]] | None,
        fixed_vram_bytes: int,
        verify_chunks: bool,
        use_isl: bool,
        owner: str,
    ) -> ChunkPartition:
        array_inputs = (
            {k: v for k, v in inputs.items() if _is_array_like(v)}
            if isinstance(inputs, Mapping)
            else {}
        )
        array_outputs = (
            {k: v for k, v in outputs.items() if _is_array_like(v)}
            if isinstance(outputs, Mapping)
            else {}
        )

        # Infer and validate consistent axis-0 length N across array-backed args.
        inferred_n: int | None = None
        if isinstance(chunks, ChunkPartition):
            inferred_n = chunks.total_size
        if total_size is not None:
            n_val = _require_int(total_size, "total_size", minimum=0)
            if inferred_n is not None and inferred_n != n_val:
                raise ValueError(
                    f"total_size ({n_val}) does not match "
                    f"ChunkPartition.total_size ({inferred_n})"
                )
            inferred_n = n_val

        for label, group in (("inputs", array_inputs), ("outputs", array_outputs)):
            for name, arr in group.items():
                if len(arr.shape) < 1:
                    raise ValueError(
                        f"{label}[{name!r}] must be at least 1-D, got shape {arr.shape}"
                    )
                axis0 = int(arr.shape[0])
                if inferred_n is None:
                    inferred_n = axis0
                elif axis0 != inferred_n:
                    raise ValueError(
                        f"{label}[{name!r}] axis-0 length ({axis0}) does not match "
                        f"domain total_size ({inferred_n})"
                    )

        if inferred_n is None and chunks is not None:
            chunk_list = tuple(chunks)
            inferred_n = max((c.write_end for c in chunk_list), default=0)

        if inferred_n is None:
            raise ValueError(
                "total_size must be provided when inputs/outputs are not array-backed"
            )

        if isinstance(chunks, ChunkPartition):
            return chunks

        if chunks is not None:
            chunk_tuple = tuple(chunks)
            fact = (
                verify_partition(
                    chunk_tuple, inferred_n, owner=owner, use_isl=use_isl
                )
                if verify_chunks
                else None
            )
            return ChunkPartition(chunks=chunk_tuple, total_size=inferred_n, fact=fact)

        # Auto-partition when chunks is None.
        in_bpe = sum(_tail_nbytes(a.shape, a.dtype) for a in array_inputs.values())
        out_bpe = sum(_tail_nbytes(a.shape, a.dtype) for a in array_outputs.values())
        if output_specs:
            for tail_shape, dt in output_specs.values():
                out_bpe += _spec_tail_nbytes(tail_shape, dt)

        if (
            chunk_size is None
            and self._max_vram_bytes is not None
            and (in_bpe + out_bpe) > 0
        ):
            return partition_chunks(
                inferred_n,
                halo=halo,
                halo_indices=halo_indices,
                max_vram_bytes=self._max_vram_bytes,
                input_bytes_per_element=in_bpe,
                output_bytes_per_element=out_bpe,
                ring_depth=self._ring_depth,
                fixed_vram_bytes=fixed_vram_bytes,
                owner=owner,
                use_isl=use_isl,
            )

        return partition_chunks(
            inferred_n,
            chunk_size=chunk_size,
            halo=halo,
            halo_indices=halo_indices,
            owner=owner,
            use_isl=use_isl,
        )

    def _prepare_step_inputs(
        self,
        chunk: ChunkSpec,
        inputs: Any,
        input_iter: Iterator[Mapping[str, Any]] | None,
        halo_inputs: Mapping[str, Any] | None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Extract host arrays to stage via H2D and passthrough kwargs for ``chunk``."""
        import numpy as np

        streamed: dict[str, np.ndarray] = {}
        passthrough: dict[str, Any] = {}

        if isinstance(inputs, Mapping):
            for name, val in inputs.items():
                if _is_array_like(val):
                    streamed[name] = _as_host_contiguous(val[chunk.read_slice])
                else:
                    passthrough[name] = val
        elif callable(inputs):
            loaded = inputs(chunk)
            if not isinstance(loaded, Mapping):
                raise TypeError(
                    f"inputs({chunk.chunk_id}) must return a mapping, "
                    f"got {type(loaded).__name__}"
                )
            for name, val in loaded.items():
                if _is_array_like(val):
                    streamed[name] = _as_host_contiguous(val)
                else:
                    passthrough[name] = val
        elif input_iter is not None:
            try:
                loaded = next(input_iter)
            except StopIteration as exc:
                raise ValueError(
                    f"inputs iterator exhausted early at chunk {chunk.chunk_id}"
                ) from exc
            if not isinstance(loaded, Mapping):
                raise TypeError(
                    f"inputs item {chunk.chunk_id} must be a mapping, "
                    f"got {type(loaded).__name__}"
                )
            for name, val in loaded.items():
                if _is_array_like(val):
                    streamed[name] = _as_host_contiguous(val)
                else:
                    passthrough[name] = val

        if halo_inputs is not None:
            idx_arr = (
                np.asarray(chunk.halo_indices, dtype=np.intp)
                if chunk.halo_indices
                else np.empty((0,), dtype=np.intp)
            )
            for hname, harr in halo_inputs.items():
                if hname in streamed or hname in passthrough:
                    raise ValueError(
                        f"chunk {chunk.chunk_id}: argument {hname!r} provided "
                        "in both inputs and halo_inputs"
                    )
                if idx_arr.size == 0:
                    streamed[hname] = np.empty(
                        (0, *harr.shape[1:]), dtype=harr.dtype
                    )
                else:
                    streamed[hname] = _as_host_contiguous(harr[idx_arr])

        return streamed, passthrough

    def _resolve_step_extra(
        self,
        step_idx: int,
        chunk: ChunkSpec,
        step_fn: Callable[[ChunkSpec], Mapping[str, Any]] | None,
        step_list: list[Mapping[str, Any]] | None,
        occupied_names: set[str],
    ) -> dict[str, Any]:
        if step_fn is not None:
            extra = step_fn(chunk)
            if not isinstance(extra, Mapping):
                raise TypeError(
                    f"step_kwargs(chunk {chunk.chunk_id}) must return a mapping, "
                    f"got {type(extra).__name__}"
                )
        elif step_list is not None:
            extra = step_list[step_idx]
            if not isinstance(extra, Mapping):
                raise TypeError(
                    f"step_kwargs[{step_idx}] must be a mapping, "
                    f"got {type(extra).__name__}"
                )
        else:
            return {}

        overlap = occupied_names.intersection(extra)
        if overlap:
            dup = sorted(overlap)[0]
            raise ValueError(
                f"chunk {chunk.chunk_id}: argument {dup!r} provided in both "
                "step_kwargs and inputs/outputs"
            )
        return dict(extra)

    def _output_shapes_and_dtypes(
        self,
        chunk: ChunkSpec,
        outputs: Mapping[str, Any] | None,
        output_specs: Mapping[str, tuple[tuple[int, ...], Any]] | None,
    ) -> dict[str, tuple[tuple[int, ...], Any]]:
        import numpy as np

        meta: dict[str, tuple[tuple[int, ...], Any]] = {}
        if outputs is not None:
            for name, arr in outputs.items():
                meta[name] = ((chunk.write_len, *arr.shape[1:]), np.dtype(arr.dtype))
        if output_specs is not None:
            for name, (tail_shape, dt) in output_specs.items():
                if name in meta:
                    raise ValueError(
                        f"argument {name!r} provided in both outputs and output_specs"
                    )
                meta[name] = ((chunk.write_len, *tail_shape), np.dtype(dt))
        return meta

    def _precompute_array_requirements(
        self,
        plan: ChunkPartition,
        inputs: Any,
        halo_inputs: Mapping[str, Any] | None,
        outputs: Mapping[str, Any] | None,
        output_specs: Mapping[str, tuple[tuple[int, ...], Any]] | None,
    ) -> tuple[dict[str, int], dict[str, int]]:
        max_read = max((c.read_len for c in plan.chunks), default=0)
        max_write = max((c.write_len for c in plan.chunks), default=0)
        max_halo = max(
            (len(c.halo_indices) if c.halo_indices else 0 for c in plan.chunks),
            default=0,
        )

        in_req: dict[str, int] = {}
        if isinstance(inputs, Mapping):
            for name, val in inputs.items():
                if _is_array_like(val):
                    in_req[name] = max_read * _tail_nbytes(val.shape, val.dtype)
        if halo_inputs is not None:
            for hname, harr in halo_inputs.items():
                in_req[hname] = max_halo * _tail_nbytes(harr.shape, harr.dtype)

        out_req: dict[str, int] = {}
        if outputs is not None:
            for name, arr in outputs.items():
                out_req[name] = max_write * _tail_nbytes(arr.shape, arr.dtype)
        if output_specs is not None:
            for name, (tail_shape, dt) in output_specs.items():
                out_req[name] = max_write * _spec_tail_nbytes(tail_shape, dt)

        return in_req, out_req

    def run(
        self,
        chunks: ChunkPartition | Sequence[ChunkSpec] | None = None,
        *,
        total_size: int | None = None,
        chunk_size: int | None = None,
        halo: int | tuple[int, int] = 0,
        halo_indices: Sequence[Sequence[int]]
        | Callable[[int, int, int], Sequence[int]]
        | None = None,
        inputs: Mapping[str, Any]
        | Callable[[ChunkSpec], Mapping[str, Any]]
        | Iterable[Mapping[str, Any]]
        | None = None,
        outputs: Mapping[str, Any] | None = None,
        halo_inputs: Mapping[str, Any] | None = None,
        output_specs: Mapping[str, tuple[tuple[int, ...], Any]] | None = None,
        output_sink: Callable[[ChunkSpec, Mapping[str, np.ndarray]], None]
        | None = None,
        fixed_kwargs: Mapping[str, Any] | None = None,
        step_kwargs: Sequence[Mapping[str, Any]]
        | Callable[[ChunkSpec], Mapping[str, Any]]
        | None = None,
        zero_outputs: bool = False,
        wait_for: Any = (),
        checking_once: Any = None,
        auto_events: bool = True,
        verify_chunks: bool = True,
        use_isl: bool = True,
        owner: str = "out_of_core",
    ) -> OutOfCoreStats:
        """Stream all chunks through the 3-stage ring and return stats."""
        base_fixed = dict(fixed_kwargs) if fixed_kwargs is not None else {}
        fixed_vram_bytes = sum(_device_nbytes(v) for v in base_fixed.values())

        plan = self._resolve_plan(
            chunks=chunks,
            total_size=total_size,
            chunk_size=chunk_size,
            halo=halo,
            halo_indices=halo_indices,
            inputs=inputs,
            outputs=outputs,
            output_specs=output_specs,
            fixed_vram_bytes=fixed_vram_bytes,
            verify_chunks=verify_chunks,
            use_isl=use_isl,
            owner=owner,
        )
        self._partition_fact = plan.fact

        n_chunks = len(plan.chunks)

        step_list: list[Mapping[str, Any]] | None = None
        step_fn: Callable[[ChunkSpec], Mapping[str, Any]] | None = None
        if step_kwargs is not None:
            if callable(step_kwargs):
                step_fn = step_kwargs
            else:
                step_list = list(step_kwargs)
                if len(step_list) != n_chunks:
                    raise ValueError(
                        f"step_kwargs length ({len(step_list)}) must match "
                        f"number of chunks ({n_chunks})"
                    )

        if output_specs is not None and output_sink is None:
            raise ValueError("output_specs requires an output_sink callback")

        if n_chunks == 0:
            if self._backend == "opencl":
                init_wait = _dedup_events_local(_normalize_wait_for_local(wait_for))
                self._last_event = self._opencl_enqueue_marker(init_wait)
            stats = OutOfCoreStats(
                total_h2d_bytes=0,
                total_d2h_bytes=0,
                peak_vram_bytes=self.allocated_vram_bytes + fixed_vram_bytes,
                n_chunks=0,
                wall_ms=0.0,
                achieved_effective_gbs=0.0,
                overlap_efficiency=0.0,
                ring_depth=self._ring_depth,
                backend=self._backend,
                partition_fact=plan.fact,
            )
            self._last_stats = stats
            return stats

        input_iter: Iterator[Mapping[str, Any]] | None = None
        if (
            inputs is not None
            and not isinstance(inputs, Mapping)
            and not callable(inputs)
        ):
            input_iter = iter(inputs)

        if self._backend == "opencl":
            stats = self._run_opencl(
                plan=plan,
                inputs=inputs,
                input_iter=input_iter,
                outputs=outputs,
                halo_inputs=halo_inputs,
                output_specs=output_specs,
                output_sink=output_sink,
                base_fixed=base_fixed,
                fixed_vram_bytes=fixed_vram_bytes,
                step_fn=step_fn,
                step_list=step_list,
                zero_outputs=zero_outputs,
                wait_for=wait_for,
                checking_once=checking_once,
                auto_events=auto_events,
            )
        elif self._backend == "cuda":
            stats = self._run_cuda(
                plan=plan,
                inputs=inputs,
                input_iter=input_iter,
                outputs=outputs,
                halo_inputs=halo_inputs,
                output_specs=output_specs,
                output_sink=output_sink,
                base_fixed=base_fixed,
                fixed_vram_bytes=fixed_vram_bytes,
                step_fn=step_fn,
                step_list=step_list,
                zero_outputs=zero_outputs,
                wait_for=wait_for,
            )
        else:
            stats = self._run_cpu(
                plan=plan,
                inputs=inputs,
                input_iter=input_iter,
                outputs=outputs,
                halo_inputs=halo_inputs,
                output_specs=output_specs,
                output_sink=output_sink,
                base_fixed=base_fixed,
                fixed_vram_bytes=fixed_vram_bytes,
                step_fn=step_fn,
                step_list=step_list,
                zero_outputs=zero_outputs,
            )

        self._last_stats = stats
        return stats

    # {{{ CPU / NumPy deterministic backend

    def _run_cpu(
        self,
        *,
        plan: ChunkPartition,
        inputs: Any,
        input_iter: Iterator[Mapping[str, Any]] | None,
        outputs: Mapping[str, Any] | None,
        halo_inputs: Mapping[str, Any] | None,
        output_specs: Mapping[str, tuple[tuple[int, ...], Any]] | None,
        output_sink: Callable[[ChunkSpec, Mapping[str, np.ndarray]], None] | None,
        base_fixed: dict[str, Any],
        fixed_vram_bytes: int,
        step_fn: Callable[[ChunkSpec], Mapping[str, Any]] | None,
        step_list: list[Mapping[str, Any]] | None,
        zero_outputs: bool,
    ) -> OutOfCoreStats:
        import numpy as np

        in_req, out_req = self._precompute_array_requirements(
            plan, inputs, halo_inputs, outputs, output_specs
        )
        if in_req or out_req:
            self._ensure_cpu_slots(in_req, out_req, fixed_vram_bytes)

        is_c_schedule = (
            getattr(self._runner, "target", None) == "c"
            and hasattr(self._runner, "launch")
            and callable(self._runner.launch)
        )

        total_h2d = 0
        total_d2h = 0
        h2d_ms = 0.0
        compute_ms = 0.0
        d2h_ms = 0.0
        t_wall_start = time.perf_counter()

        for c_idx, chunk in enumerate(plan.chunks):
            slot = c_idx % self._ring_depth

            # Stage 1: H2D (copy chunk + halo slice into fixed slot buffer)
            t0 = time.perf_counter()
            streamed_in, passthrough = self._prepare_step_inputs(
                chunk, inputs, input_iter, halo_inputs
            )
            out_meta = self._output_shapes_and_dtypes(chunk, outputs, output_specs)

            # Grow slots lazily if inputs came from a generator / loader.
            lazy_in = {
                k: arr.nbytes
                for k, arr in streamed_in.items()
                if self._in_nbytes.get(k, -1) < arr.nbytes or k not in self._in_slots
            }
            lazy_out = {
                k: int(np.prod(sh, dtype=np.int64)) * np.dtype(dt).itemsize
                for k, (sh, dt) in out_meta.items()
                if self._out_nbytes.get(k, -1)
                < int(np.prod(sh, dtype=np.int64)) * np.dtype(dt).itemsize
                or k not in self._out_slots
            }
            if lazy_in or lazy_out:
                self._ensure_cpu_slots(lazy_in, lazy_out, fixed_vram_bytes)

            call_kwargs: dict[str, Any] = dict(base_fixed)
            call_kwargs.update(passthrough)
            for name, host_arr in streamed_in.items():
                nbytes = host_arr.nbytes
                slot_buf = self._in_slots[name][slot]
                view = slot_buf[:nbytes].view(host_arr.dtype).reshape(host_arr.shape)
                if nbytes > 0:
                    np.copyto(view, host_arr)
                    total_h2d += nbytes
                call_kwargs[name] = view
            h2d_ms += (time.perf_counter() - t0) * 1e3

            # Stage 2: Compute on slot views
            t1 = time.perf_counter()
            out_views: dict[str, np.ndarray] = {}
            for name, (shape, dt) in out_meta.items():
                nbytes = int(np.prod(shape, dtype=np.int64)) * np.dtype(dt).itemsize
                slot_buf = self._out_slots[name][slot]
                out_view = slot_buf[:nbytes].view(dt).reshape(shape)
                if zero_outputs and nbytes > 0:
                    out_view.fill(0)
                out_views[name] = out_view
                call_kwargs[name] = out_view

            occupied = set(streamed_in) | set(passthrough) | set(out_meta)
            extra = self._resolve_step_extra(
                c_idx, chunk, step_fn, step_list, occupied
            )
            call_kwargs.update(extra)

            if is_c_schedule:
                self._runner.launch(None, **call_kwargs)
            else:
                result = self._runner(**call_kwargs)
                if result is not None and out_views:
                    if isinstance(result, Mapping):
                        for oname, oval in result.items():
                            if oname in out_views:
                                np.copyto(out_views[oname], np.asarray(oval))
                    elif len(out_views) == 1:
                        only_view = next(iter(out_views.values()))
                        np.copyto(only_view, np.asarray(result))
            compute_ms += (time.perf_counter() - t1) * 1e3

            # Stage 3: D2H (commit disjoint output slice back to host / memmap / sink)
            t2 = time.perf_counter()
            sink_payload: dict[str, np.ndarray] | None = (
                {} if output_sink is not None else None
            )
            for name, out_view in out_views.items():
                total_d2h += out_view.nbytes
                if outputs is not None and name in outputs:
                    dst = outputs[name][chunk.write_slice]
                    np.copyto(dst, out_view)
                if sink_payload is not None:
                    sink_payload[name] = out_view.copy()
            if output_sink is not None and sink_payload is not None:
                output_sink(chunk, sink_payload)
            d2h_ms += (time.perf_counter() - t2) * 1e3

        wall_ms = (time.perf_counter() - t_wall_start) * 1e3
        peak_vram = self.allocated_vram_bytes + fixed_vram_bytes
        return OutOfCoreStats(
            total_h2d_bytes=total_h2d,
            total_d2h_bytes=total_d2h,
            peak_vram_bytes=peak_vram,
            n_chunks=len(plan.chunks),
            wall_ms=wall_ms,
            achieved_effective_gbs=_compute_effective_gbs(
                total_h2d, total_d2h, wall_ms
            ),
            overlap_efficiency=_compute_overlap_efficiency(
                wall_ms, h2d_ms, compute_ms, d2h_ms, self._ring_depth
            ),
            ring_depth=self._ring_depth,
            backend="cpu",
            h2d_ms=h2d_ms,
            compute_ms=compute_ms,
            d2h_ms=d2h_ms,
            partition_fact=plan.fact,
        )

    # }}}

    # {{{ OpenCL 3-queue async event-chained ring backend

    def _run_opencl(
        self,
        *,
        plan: ChunkPartition,
        inputs: Any,
        input_iter: Iterator[Mapping[str, Any]] | None,
        outputs: Mapping[str, Any] | None,
        halo_inputs: Mapping[str, Any] | None,
        output_specs: Mapping[str, tuple[tuple[int, ...], Any]] | None,
        output_sink: Callable[[ChunkSpec, Mapping[str, np.ndarray]], None] | None,
        base_fixed: dict[str, Any],
        fixed_vram_bytes: int,
        step_fn: Callable[[ChunkSpec], Mapping[str, Any]] | None,
        step_list: list[Mapping[str, Any]] | None,
        zero_outputs: bool,
        wait_for: Any,
        checking_once: Any,
        auto_events: bool,
    ) -> OutOfCoreStats:
        import numpy as np

        from loopty.compiled import _collect_arg_events
        from loopty.device_contract import invalidate_checked

        once_key = (
            self._checking_once
            if checking_once is None
            else _normalize_checking_once_local(checking_once)
        )
        init_wait = _normalize_wait_for_local(wait_for)
        if auto_events and base_fixed:
            _collect_arg_events(base_fixed, init_wait)
        init_wait = _dedup_events_local(init_wait)

        in_req, out_req = self._precompute_array_requirements(
            plan, inputs, halo_inputs, outputs, output_specs
        )
        if in_req or out_req:
            self._ensure_opencl_slots(in_req, out_req, fixed_vram_bytes)

        n_chunks = len(plan.chunks)
        ring = self._ring_depth
        separate_h2d = self._h2d_queue is not self._compute_queue
        separate_d2h = self._d2h_queue is not self._compute_queue

        compute_evs: list[Any] = [None] * n_chunks
        slot_h2d_evs: list[list[Any]] = [[] for _ in range(ring)]
        slot_d2h_evs: list[list[Any]] = [[] for _ in range(ring)]
        # Pending host-side commits (for pinned/non-contiguous outputs or output_sink)
        # tuple of (chunk, list of (out_name, stage_arr, direct_dst_or_None))
        slot_commits: list[
            tuple[ChunkSpec, list[tuple[str, np.ndarray, np.ndarray | None]]] | None
        ] = [None] * ring

        all_h2d_evs: list[Any] = []
        all_d2h_evs: list[Any] = []
        total_h2d = 0
        total_d2h = 0
        host_h2d_ms = 0.0
        host_compute_ms = 0.0
        host_d2h_ms = 0.0

        def _commit_slot(slot_idx: int) -> None:
            pending = slot_commits[slot_idx]
            evs = slot_d2h_evs[slot_idx]
            if evs:
                self._opencl_wait_events(evs)
            if pending is not None:
                p_chunk, items = pending
                sink_map: dict[str, np.ndarray] | None = (
                    {} if output_sink is not None else None
                )
                for oname, stage_arr, dst_slice in items:
                    if self._pinned:
                        _hb, mapped = self._pinned_out[oname][slot_idx]
                        src_view = (
                            mapped[: stage_arr.nbytes]
                            .view(stage_arr.dtype)
                            .reshape(stage_arr.shape)
                        )
                        if dst_slice is not None:
                            np.copyto(dst_slice, src_view)
                        if sink_map is not None:
                            sink_map[oname] = src_view.copy()
                    else:
                        if dst_slice is not None:
                            np.copyto(dst_slice, stage_arr)
                        if sink_map is not None:
                            sink_map[oname] = stage_arr.copy()
                if output_sink is not None and sink_map is not None:
                    output_sink(p_chunk, sink_map)
                slot_commits[slot_idx] = None
            self._in_flight_d2h_refs[slot_idx] = []

        t_wall_start = time.perf_counter()

        for c, chunk in enumerate(plan.chunks):
            s = c % ring

            # Prepare chunk inputs + check lazy slot growth (generator/loader path).
            t_h0 = time.perf_counter()
            streamed_in, passthrough = self._prepare_step_inputs(
                chunk, inputs, input_iter, halo_inputs
            )
            out_meta = self._output_shapes_and_dtypes(chunk, outputs, output_specs)

            lazy_in = {
                k: arr.nbytes
                for k, arr in streamed_in.items()
                if self._in_nbytes.get(k, -1) < arr.nbytes or k not in self._in_slots
            }
            lazy_out = {
                k: int(np.prod(sh, dtype=np.int64)) * np.dtype(dt).itemsize
                for k, (sh, dt) in out_meta.items()
                if self._out_nbytes.get(k, -1)
                < int(np.prod(sh, dtype=np.int64)) * np.dtype(dt).itemsize
                or k not in self._out_slots
            }
            if lazy_in or lazy_out:
                # Drain active ring work in ascending chunk order before resizing.
                active_evs = _dedup_events_local(
                    [
                        ev
                        for evs in (*slot_h2d_evs, *slot_d2h_evs)
                        for ev in evs
                    ]
                    + [ev for ev in compute_evs[max(0, c - ring) : c] if ev is not None]
                )
                if active_evs:
                    self._opencl_wait_events(active_evs)
                for prev_c in range(max(0, c - ring), c):
                    r_i = prev_c % ring
                    if slot_commits[r_i] is not None or slot_d2h_evs[r_i]:
                        _commit_slot(r_i)
                        slot_d2h_evs[r_i] = []
                    slot_h2d_evs[r_i] = []
                    self._in_flight_h2d_refs[r_i] = []
                self._ensure_opencl_slots(lazy_in, lazy_out, fixed_vram_bytes)

            # Release host input refs from slot s only after H2D[c - R] completed.
            if c >= ring and slot_h2d_evs[s]:
                self._opencl_wait_events(slot_h2d_evs[s])
                self._in_flight_h2d_refs[s] = []

            # Stage 1 (H2D on h2d_queue): waits on Compute[c - R]
            h2d_wait: list[Any] = []
            if c >= ring:
                prev_slot_compute = compute_evs[c - ring]
                if prev_slot_compute is not None:
                    h2d_wait.append(prev_slot_compute)
            elif init_wait:
                h2d_wait.extend(init_wait)
            h2d_wait = _dedup_events_local(h2d_wait)

            step_h2d_evs: list[Any] = []
            step_h2d_refs: list[Any] = []
            call_kwargs: dict[str, Any] = dict(base_fixed)
            call_kwargs.update(passthrough)

            for arg_name, host_arr in streamed_in.items():
                slot_buf = self._in_slots[arg_name][s]
                if host_arr.nbytes > 0:
                    h2d_ev = self._opencl_enqueue_h2d(
                        arg_name, s, host_arr, h2d_wait, slot_h2d_evs[s]
                    )
                    if h2d_ev is not None:
                        step_h2d_evs.append(h2d_ev)
                        all_h2d_evs.append(h2d_ev)
                    step_h2d_refs.append(host_arr)
                    total_h2d += host_arr.nbytes
                dev_view = self._opencl_make_device_view(
                    slot_buf, host_arr.shape, host_arr.dtype
                )
                if c >= ring and once_key != ():
                    invalidate_checked(dev_view)
                call_kwargs[arg_name] = dev_view

            if separate_h2d and step_h2d_evs and hasattr(self._h2d_queue, "flush"):
                self._h2d_queue.flush()

            self._in_flight_h2d_refs[s] = step_h2d_refs
            slot_h2d_evs[s] = step_h2d_evs
            host_h2d_ms += (time.perf_counter() - t_h0) * 1e3

            # Stage 2 (Compute on compute_queue):
            # waits on [H2D[c], D2H[c - R], (Compute[c - 1] if serialized)]
            t_c0 = time.perf_counter()
            compute_wait: list[Any] = list(step_h2d_evs)
            if init_wait and (
                c == 0 or (not self._serialize_compute and not step_h2d_evs)
            ):
                compute_wait.extend(init_wait)
            if c >= ring and slot_d2h_evs[s]:
                compute_wait.extend(slot_d2h_evs[s])
            if self._serialize_compute and c > 0 and compute_evs[c - 1] is not None:
                compute_wait.append(compute_evs[c - 1])

            occupied = set(streamed_in) | set(passthrough) | set(out_meta)
            extra = self._resolve_step_extra(c, chunk, step_fn, step_list, occupied)
            call_kwargs.update(extra)

            if auto_events and extra:
                _collect_arg_events(extra, compute_wait)
            if auto_events and passthrough:
                _collect_arg_events(passthrough, compute_wait)
            compute_wait = _dedup_events_local(compute_wait)

            fill_evs: list[Any] = []
            for oname, (oshape, odtype) in out_meta.items():
                oslot_buf = self._out_slots[oname][s]
                onbytes = (
                    int(np.prod(oshape, dtype=np.int64)) * np.dtype(odtype).itemsize
                )
                if zero_outputs and onbytes > 0:
                    fev = self._opencl_enqueue_fill_zero(
                        oslot_buf, onbytes, compute_wait
                    )
                    if fev is not None:
                        fill_evs.append(fev)
                out_view = self._opencl_make_device_view(oslot_buf, oshape, odtype)
                call_kwargs[oname] = out_view

            if fill_evs:
                compute_wait = _dedup_events_local(fill_evs)

            launch_kw: dict[str, Any] = {"wait_for": compute_wait or None}
            if self._supports_checking_once and once_key != ():
                launch_kw["checking_once"] = once_key
            if self._supports_auto_events:
                launch_kw["auto_events"] = False

            compute_ev = self._runner.launch(
                self._compute_queue, **launch_kw, **call_kwargs
            )
            compute_evs[c] = compute_ev

            if (separate_h2d or separate_d2h) and hasattr(self._compute_queue, "flush"):
                self._compute_queue.flush()
            host_compute_ms += (time.perf_counter() - t_c0) * 1e3

            # Stage 3 (D2H on d2h_queue):
            # Retire slot s's previous D2H[c - R] (freeing host dst refs / pinned
            # out buffers and invoking output_sink in chunk order) before enqueueing
            # D2H[c] waiting on Compute[c].
            t_d0 = time.perf_counter()
            if c >= ring and (slot_commits[s] is not None or slot_d2h_evs[s]):
                _commit_slot(s)

            d2h_wait = [compute_ev] if compute_ev is not None else []
            step_d2h_evs: list[Any] = []
            step_d2h_refs: list[Any] = []
            commit_items: list[tuple[str, np.ndarray, np.ndarray | None]] = []

            for oname, (oshape, odtype) in out_meta.items():
                onbytes = (
                    int(np.prod(oshape, dtype=np.int64)) * np.dtype(odtype).itemsize
                )
                dst_slice = (
                    outputs[oname][chunk.write_slice]
                    if outputs is not None and oname in outputs
                    else None
                )
                direct_dma = (
                    dst_slice is not None
                    and isinstance(dst_slice, np.ndarray)
                    and dst_slice.flags.c_contiguous
                    and dst_slice.flags.writeable
                    and not self._pinned
                    and output_sink is None
                )
                if direct_dma:
                    assert dst_slice is not None
                    dma_dst = dst_slice
                else:
                    dma_dst = np.empty(oshape, dtype=odtype)
                    commit_items.append((oname, dma_dst, dst_slice))

                if onbytes > 0:
                    d2h_ev = self._opencl_enqueue_d2h(oname, s, dma_dst, d2h_wait)
                    if d2h_ev is not None:
                        step_d2h_evs.append(d2h_ev)
                        all_d2h_evs.append(d2h_ev)
                    step_d2h_refs.append(dma_dst)
                    total_d2h += onbytes

            if separate_d2h and step_d2h_evs and hasattr(self._d2h_queue, "flush"):
                self._d2h_queue.flush()

            slot_d2h_evs[s] = step_d2h_evs
            self._in_flight_d2h_refs[s] = step_d2h_refs
            slot_commits[s] = (chunk, commit_items) if commit_items else None
            host_d2h_ms += (time.perf_counter() - t_d0) * 1e3

        # Final drain in exact ascending chunk_id order for remaining ring slots.
        tail_start = max(0, n_chunks - ring)
        for c in range(tail_start, n_chunks):
            _commit_slot(c % ring)

        # Ensure final compute event completed even if there were no streamed outputs.
        final_evs = _dedup_events_local(
            [ev for evs in slot_d2h_evs for ev in evs] + [compute_evs[-1]]
        )
        if final_evs:
            self._opencl_wait_events(final_evs)
        self._last_event = (
            all_d2h_evs[-1] if all_d2h_evs else compute_evs[-1]
        )

        # Release host references cleanly.
        self._in_flight_h2d_refs = [[] for _ in range(ring)]
        self._in_flight_d2h_refs = [[] for _ in range(ring)]

        wall_ms = (time.perf_counter() - t_wall_start) * 1e3

        # Prefer exact device profiling timestamps when enabled on events.
        prof_h2d = [
            t for ev in all_h2d_evs if (t := _event_elapsed_ms(ev)) is not None
        ]
        prof_comp = [
            t for ev in compute_evs if (t := _event_elapsed_ms(ev)) is not None
        ]
        prof_d2h = [
            t for ev in all_d2h_evs if (t := _event_elapsed_ms(ev)) is not None
        ]

        h2d_ms = sum(prof_h2d) if prof_h2d else host_h2d_ms
        compute_ms = sum(prof_comp) if prof_comp else host_compute_ms
        d2h_ms = sum(prof_d2h) if prof_d2h else host_d2h_ms

        peak_vram = self.allocated_vram_bytes + fixed_vram_bytes
        return OutOfCoreStats(
            total_h2d_bytes=total_h2d,
            total_d2h_bytes=total_d2h,
            peak_vram_bytes=peak_vram,
            n_chunks=n_chunks,
            wall_ms=wall_ms,
            achieved_effective_gbs=_compute_effective_gbs(
                total_h2d, total_d2h, wall_ms
            ),
            overlap_efficiency=_compute_overlap_efficiency(
                wall_ms, h2d_ms, compute_ms, d2h_ms, self._ring_depth
            ),
            ring_depth=self._ring_depth,
            backend="opencl",
            h2d_ms=h2d_ms,
            compute_ms=compute_ms,
            d2h_ms=d2h_ms,
            partition_fact=plan.fact,
        )

    # }}}

    # {{{ CUDA 3-stream async event-chained ring backend

    def _run_cuda(
        self,
        *,
        plan: ChunkPartition,
        inputs: Any,
        input_iter: Iterator[Mapping[str, Any]] | None,
        outputs: Mapping[str, Any] | None,
        halo_inputs: Mapping[str, Any] | None,
        output_specs: Mapping[str, tuple[tuple[int, ...], Any]] | None,
        output_sink: Callable[[ChunkSpec, Mapping[str, np.ndarray]], None] | None,
        base_fixed: dict[str, Any],
        fixed_vram_bytes: int,
        step_fn: Callable[[ChunkSpec], Mapping[str, Any]] | None,
        step_list: list[Mapping[str, Any]] | None,
        zero_outputs: bool,
        wait_for: Any,
    ) -> OutOfCoreStats:
        import numpy as np

        init_wait = _dedup_events_local(_normalize_wait_for_local(wait_for))
        in_req, out_req = self._precompute_array_requirements(
            plan, inputs, halo_inputs, outputs, output_specs
        )
        if in_req or out_req:
            self._cuda_ensure_slots(in_req, out_req, fixed_vram_bytes)
        else:
            self._cuda_init_runtime()

        n_chunks = len(plan.chunks)
        ring = self._ring_depth
        compute_evs: list[Any] = [None] * n_chunks
        slot_h2d_evs: list[list[Any]] = [[] for _ in range(ring)]
        slot_d2h_evs: list[list[Any]] = [[] for _ in range(ring)]
        slot_commits: list[
            tuple[ChunkSpec, list[tuple[str, np.ndarray, np.ndarray | None]]] | None
        ] = [None] * ring

        total_h2d = 0
        total_d2h = 0
        host_h2d_ms = 0.0
        host_compute_ms = 0.0
        host_d2h_ms = 0.0

        def _commit_slot(slot_idx: int) -> None:
            for ev in slot_d2h_evs[slot_idx]:
                self._cuda_sync_event(ev)
            pending = slot_commits[slot_idx]
            if pending is not None:
                p_chunk, items = pending
                sink_map: dict[str, np.ndarray] | None = (
                    {} if output_sink is not None else None
                )
                for oname, stage_arr, dst_slice in items:
                    if dst_slice is not None:
                        np.copyto(dst_slice, stage_arr)
                    if sink_map is not None:
                        sink_map[oname] = stage_arr.copy()
                if output_sink is not None and sink_map is not None:
                    output_sink(p_chunk, sink_map)
                slot_commits[slot_idx] = None
            self._in_flight_d2h_refs[slot_idx] = []

        t_wall_start = time.perf_counter()

        for c, chunk in enumerate(plan.chunks):
            s = c % ring

            t_h0 = time.perf_counter()
            streamed_in, passthrough = self._prepare_step_inputs(
                chunk, inputs, input_iter, halo_inputs
            )
            out_meta = self._output_shapes_and_dtypes(chunk, outputs, output_specs)

            lazy_in = {
                k: arr.nbytes
                for k, arr in streamed_in.items()
                if self._in_nbytes.get(k, -1) < arr.nbytes or k not in self._in_slots
            }
            lazy_out = {
                k: int(np.prod(sh, dtype=np.int64)) * np.dtype(dt).itemsize
                for k, (sh, dt) in out_meta.items()
                if self._out_nbytes.get(k, -1)
                < int(np.prod(sh, dtype=np.int64)) * np.dtype(dt).itemsize
                or k not in self._out_slots
            }
            if lazy_in or lazy_out:
                for prev_c in range(max(0, c - ring), c):
                    r_i = prev_c % ring
                    for ev in slot_h2d_evs[r_i]:
                        self._cuda_sync_event(ev)
                    slot_h2d_evs[r_i] = []
                    self._in_flight_h2d_refs[r_i] = []
                    _commit_slot(r_i)
                    slot_d2h_evs[r_i] = []
                for ev in compute_evs[max(0, c - ring) : c]:
                    self._cuda_sync_event(ev)
                self._cuda_ensure_slots(lazy_in, lazy_out, fixed_vram_bytes)

            # Release host input refs from slot s only after H2D[c - R] completed.
            if c >= ring and slot_h2d_evs[s]:
                for ev in slot_h2d_evs[s]:
                    self._cuda_sync_event(ev)
                self._in_flight_h2d_refs[s] = []

            # Stage 1: H2D on h2d_stream waits on Compute[c - R]
            h2d_wait: list[Any] = []
            if c >= ring and compute_evs[c - ring] is not None:
                h2d_wait.append(compute_evs[c - ring])
            elif init_wait:
                h2d_wait.extend(init_wait)
            h2d_wait = _dedup_events_local(h2d_wait)

            step_h2d_evs: list[Any] = []
            step_h2d_refs: list[Any] = []
            call_kwargs: dict[str, Any] = dict(base_fixed)
            call_kwargs.update(passthrough)

            for arg_name, host_arr in streamed_in.items():
                if host_arr.nbytes > 0:
                    ev = self._cuda_enqueue_h2d(arg_name, s, host_arr, h2d_wait)
                    if ev is not None:
                        step_h2d_evs.append(ev)
                    step_h2d_refs.append(host_arr)
                    total_h2d += host_arr.nbytes
                call_kwargs[arg_name] = self._cuda_make_view(
                    self._in_slots[arg_name][s], host_arr.shape, host_arr.dtype
                )
            self._in_flight_h2d_refs[s] = step_h2d_refs
            slot_h2d_evs[s] = step_h2d_evs
            host_h2d_ms += (time.perf_counter() - t_h0) * 1e3

            # Stage 2: Compute on compute_stream waits on [H2D[c], D2H[c - R]]
            t_c0 = time.perf_counter()
            compute_wait: list[Any] = list(step_h2d_evs)
            if init_wait and (
                c == 0 or (not self._serialize_compute and not step_h2d_evs)
            ):
                compute_wait.extend(init_wait)
            if c >= ring and slot_d2h_evs[s]:
                compute_wait.extend(slot_d2h_evs[s])
            if self._serialize_compute and c > 0 and compute_evs[c - 1] is not None:
                compute_wait.append(compute_evs[c - 1])
            compute_wait = _dedup_events_local(compute_wait)

            zero_views: list[Any] = []
            for oname, (oshape, odtype) in out_meta.items():
                oview = self._cuda_make_view(self._out_slots[oname][s], oshape, odtype)
                if zero_outputs:
                    zero_views.append(oview)
                call_kwargs[oname] = oview

            occupied = set(streamed_in) | set(passthrough) | set(out_meta)
            extra = self._resolve_step_extra(c, chunk, step_fn, step_list, occupied)
            call_kwargs.update(extra)

            compute_ev = self._cuda_launch(call_kwargs, compute_wait, zero_views)
            compute_evs[c] = compute_ev
            host_compute_ms += (time.perf_counter() - t_c0) * 1e3

            # Stage 3: D2H on d2h_stream waits on Compute[c]
            t_d0 = time.perf_counter()
            if c >= ring and (slot_commits[s] is not None or slot_d2h_evs[s]):
                _commit_slot(s)

            d2h_wait = [compute_ev] if compute_ev is not None else []
            step_d2h_evs: list[Any] = []
            step_d2h_refs: list[Any] = []
            commit_items: list[tuple[str, np.ndarray, np.ndarray | None]] = []

            for oname, (oshape, odtype) in out_meta.items():
                onbytes = (
                    int(np.prod(oshape, dtype=np.int64)) * np.dtype(odtype).itemsize
                )
                dst_slice = (
                    outputs[oname][chunk.write_slice]
                    if outputs is not None and oname in outputs
                    else None
                )
                direct_dma = (
                    dst_slice is not None
                    and isinstance(dst_slice, np.ndarray)
                    and dst_slice.flags.c_contiguous
                    and dst_slice.flags.writeable
                    and output_sink is None
                )
                if direct_dma:
                    assert dst_slice is not None
                    dma_dst = dst_slice
                else:
                    dma_dst = np.empty(oshape, dtype=odtype)
                    commit_items.append((oname, dma_dst, dst_slice))

                if onbytes > 0:
                    d2h_ev = self._cuda_enqueue_d2h(oname, s, dma_dst, d2h_wait)
                    if d2h_ev is not None:
                        step_d2h_evs.append(d2h_ev)
                    step_d2h_refs.append(dma_dst)
                    total_d2h += onbytes

            slot_d2h_evs[s] = step_d2h_evs
            self._in_flight_d2h_refs[s] = step_d2h_refs
            slot_commits[s] = (chunk, commit_items) if commit_items else None
            host_d2h_ms += (time.perf_counter() - t_d0) * 1e3

        tail_start = max(0, n_chunks - ring)
        for c in range(tail_start, n_chunks):
            _commit_slot(c % ring)
        self._cuda_sync_event(compute_evs[-1])
        self._last_event = (
            slot_d2h_evs[(n_chunks - 1) % ring][-1]
            if slot_d2h_evs[(n_chunks - 1) % ring]
            else compute_evs[-1]
        )
        self._in_flight_h2d_refs = [[] for _ in range(ring)]
        self._in_flight_d2h_refs = [[] for _ in range(ring)]

        wall_ms = (time.perf_counter() - t_wall_start) * 1e3
        peak_vram = self.allocated_vram_bytes + fixed_vram_bytes
        return OutOfCoreStats(
            total_h2d_bytes=total_h2d,
            total_d2h_bytes=total_d2h,
            peak_vram_bytes=peak_vram,
            n_chunks=n_chunks,
            wall_ms=wall_ms,
            achieved_effective_gbs=_compute_effective_gbs(
                total_h2d, total_d2h, wall_ms
            ),
            overlap_efficiency=_compute_overlap_efficiency(
                wall_ms, host_h2d_ms, host_compute_ms, host_d2h_ms, self._ring_depth
            ),
            ring_depth=self._ring_depth,
            backend="cuda",
            h2d_ms=host_h2d_ms,
            compute_ms=host_compute_ms,
            d2h_ms=host_d2h_ms,
            partition_fact=plan.fact,
        )

    # }}}

    # }}}


def stream_out_of_core(
    runner: Any,
    *,
    chunks: ChunkPartition | Sequence[ChunkSpec] | None = None,
    total_size: int | None = None,
    chunk_size: int | None = None,
    halo: int | tuple[int, int] = 0,
    halo_indices: Sequence[Sequence[int]]
    | Callable[[int, int, int], Sequence[int]]
    | None = None,
    inputs: Mapping[str, Any]
    | Callable[[ChunkSpec], Mapping[str, Any]]
    | Iterable[Mapping[str, Any]]
    | None = None,
    outputs: Mapping[str, Any] | None = None,
    halo_inputs: Mapping[str, Any] | None = None,
    output_specs: Mapping[str, tuple[tuple[int, ...], Any]] | None = None,
    output_sink: Callable[[ChunkSpec, Mapping[str, np.ndarray]], None] | None = None,
    fixed_kwargs: Mapping[str, Any] | None = None,
    step_kwargs: Sequence[Mapping[str, Any]]
    | Callable[[ChunkSpec], Mapping[str, Any]]
    | None = None,
    backend: str | None = None,
    queue: Any = None,
    h2d_queue: Any = None,
    d2h_queue: Any = None,
    device: Any = 0,
    h2d_stream: Any = None,
    compute_stream: Any = None,
    d2h_stream: Any = None,
    ring_depth: int = 3,
    max_vram_bytes: int | None = None,
    pinned: bool = False,
    zero_outputs: bool = False,
    checking_once: Any = (),
    wait_for: Any = (),
    auto_events: bool = True,
    profile: bool = False,
    serialize_compute: bool = True,
    verify_chunks: bool = True,
    use_isl: bool = True,
    owner: str = "out_of_core",
) -> OutOfCoreStats:
    """Execute ``runner`` out-of-core across a verified 3-queue triple-buffered ring.

    Convenience wrapper around :class:`OutOfCoreStream` returning
    :class:`OutOfCoreStats` (including the ISL-verified partition ``Fact``).
    """
    stream = OutOfCoreStream(
        runner,
        backend=backend,
        queue=queue,
        h2d_queue=h2d_queue,
        d2h_queue=d2h_queue,
        device=device,
        h2d_stream=h2d_stream,
        compute_stream=compute_stream,
        d2h_stream=d2h_stream,
        ring_depth=ring_depth,
        max_vram_bytes=max_vram_bytes,
        pinned=pinned,
        checking_once=checking_once,
        profile=profile,
        serialize_compute=serialize_compute,
    )
    return stream.run(
        chunks,
        total_size=total_size,
        chunk_size=chunk_size,
        halo=halo,
        halo_indices=halo_indices,
        inputs=inputs,
        outputs=outputs,
        halo_inputs=halo_inputs,
        output_specs=output_specs,
        output_sink=output_sink,
        fixed_kwargs=fixed_kwargs,
        step_kwargs=step_kwargs,
        zero_outputs=zero_outputs,
        wait_for=wait_for,
        checking_once=checking_once,
        auto_events=auto_events,
        verify_chunks=verify_chunks,
        use_isl=use_isl,
        owner=owner,
    )


# }}}
