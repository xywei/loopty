# SPDX-License-Identifier: MIT
# ruff: noqa: F821
# mypy: disable-error-code="type-arg,valid-type"
# pyright: reportInvalidTypeArguments=false, reportInvalidTypeForm=false
# pyright: reportUnboundVariable=false, reportAttributeAccessIssue=false
"""Cost-balanced parallel work partitioning for ragged & variable-cost workloads.

Replaces ad-hoc Python cost-chunking loops with compiled Loopty prefix-sum and
binary-search boundary kernels plus checked disjoint-cover verification:

- :func:`partition_by_cost`: partition ``[0, N)`` into cost-balanced
  ``[start, end)`` ranges by target chunk count (``n_chunks``) or maximum cost
  per chunk (``max_cost_per_chunk``), backed by compiled Loopty C99 kernels
  (:data:`cost_prefix_sum`, :data:`cost_search_boundaries`,
  :data:`cost_greedy_boundaries`) with zero Python per-item loops.
- :func:`run_cost_balanced`: execute a per-range callable across cost-balanced
  chunks sequentially or across worker threads (ideal when calling
  GIL-releasing compiled Loopty C99 kernels).
- :class:`CostChunk`, :class:`CostPartition`, :class:`CostBalancedResult`:
  immutable, strictly typed partition descriptors with imbalance metrics and
  contiguous ``int64`` boundary arrays ready for OpenMP chunk loops.

Design invariants:
- Strictly lazy: importing ``loopty.pipeline.cost_partition`` pulls in zero
  heavy dependencies (``numpy``, ``loopy``, ``islpy``, ``lanky`` load only on
  first call).
"""

from __future__ import annotations

import math
import os
import time
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any, no_type_check, overload

if TYPE_CHECKING:
    import numpy as np

    cost_greedy_boundaries: Any
    cost_prefix_sum: Any
    cost_search_boundaries: Any

__all__ = [
    "CostBalancedResult",
    "CostChunk",
    "CostPartition",
    "cost_greedy_boundaries",
    "cost_prefix_sum",
    "cost_search_boundaries",
    "partition_by_cost",
    "run_cost_balanced",
]

_KERNEL_NAMES: frozenset[str] = frozenset(
    {
        "cost_greedy_boundaries",
        "cost_prefix_sum",
        "cost_search_boundaries",
    }
)


def _require_pos_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value}")
    return value


@dataclass(frozen=True)
class CostChunk:
    """One contiguous ``[start, end)`` range in a :class:`CostPartition`."""

    chunk_id: int
    start: int
    end: int
    cost: int | float

    def __post_init__(self) -> None:
        if isinstance(self.chunk_id, bool) or not isinstance(self.chunk_id, int):
            raise TypeError(
                f"chunk_id must be an int, got {type(self.chunk_id).__name__}"
            )
        if self.chunk_id < 0:
            raise ValueError(f"chunk_id must be >= 0, got {self.chunk_id}")
        if (
            isinstance(self.start, bool)
            or not isinstance(self.start, int)
            or isinstance(self.end, bool)
            or not isinstance(self.end, int)
        ):
            raise TypeError("start and end must be integers")
        if self.start < 0 or self.end < self.start:
            raise ValueError(f"invalid chunk range [{self.start}, {self.end})")
        if isinstance(self.cost, bool) or not isinstance(self.cost, int | float):
            raise TypeError(f"cost must be numeric, got {type(self.cost).__name__}")
        if math.isnan(float(self.cost)) or math.isinf(float(self.cost)):
            raise ValueError(f"cost must be finite, got {self.cost!r}")
        if float(self.cost) < 0.0:
            raise ValueError(f"cost must be non-negative, got {self.cost!r}")

    @property
    def size(self) -> int:
        """Number of items ``end - start`` in this chunk."""
        return self.end - self.start

    @property
    def as_slice(self) -> slice:
        """Python slice ``slice(start, end)`` covering this chunk."""
        return slice(self.start, self.end)

    @property
    def is_empty(self) -> bool:
        """Return ``True`` if ``start == end``."""
        return self.start == self.end


@dataclass(frozen=True)
class CostPartition(Sequence[CostChunk]):
    """Verified cost-balanced partition of ``[0, total_items)``."""

    chunks: tuple[CostChunk, ...]
    total_items: int
    total_cost: int | float
    fact: Any = None

    @overload
    def __getitem__(self, index: int) -> CostChunk: ...

    @overload
    def __getitem__(self, index: slice) -> tuple[CostChunk, ...]: ...

    def __getitem__(self, index: int | slice) -> CostChunk | tuple[CostChunk, ...]:
        return self.chunks[index]

    def __len__(self) -> int:
        return len(self.chunks)

    def __iter__(self) -> Iterator[CostChunk]:
        return iter(self.chunks)

    @property
    def n_chunks(self) -> int:
        """Number of chunks in this partition."""
        return len(self.chunks)

    @property
    def ranges(self) -> tuple[tuple[int, int], ...]:
        """Tuple of ``(start, end)`` half-open index pairs."""
        return tuple((c.start, c.end) for c in self.chunks)

    @property
    def costs(self) -> tuple[int | float, ...]:
        """Per-chunk total costs."""
        return tuple(c.cost for c in self.chunks)

    @property
    def max_chunk_cost(self) -> int | float:
        """Maximum cost assigned to any chunk (``0`` if empty)."""
        return max((c.cost for c in self.chunks), default=0)

    @property
    def min_chunk_cost(self) -> int | float:
        """Minimum cost assigned to any chunk (``0`` if empty)."""
        return min((c.cost for c in self.chunks), default=0)

    @property
    def imbalance_ratio(self) -> float:
        """Load imbalance ``max_chunk_cost / mean_chunk_cost`` (``1.0`` ideal)."""
        if not self.chunks or float(self.total_cost) <= 0.0:
            return 1.0
        mean_cost = float(self.total_cost) / len(self.chunks)
        return float(self.max_chunk_cost) / mean_cost

    def offsets_array(self) -> np.ndarray:
        """Return contiguous ``int64`` offsets ``[0, end_0, ..., total_items]``."""
        import numpy as np

        if not self.chunks:
            return np.zeros(1, dtype=np.int64)
        out = np.empty(len(self.chunks) + 1, dtype=np.int64)
        out[0] = self.chunks[0].start
        for idx, chunk in enumerate(self.chunks):
            out[idx + 1] = chunk.end
        return out

    def to_bounds_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        """Return contiguous ``int64`` ``(starts, ends)`` arrays for C99/OpenMP."""
        import numpy as np

        n = len(self.chunks)
        starts = np.empty(n, dtype=np.int64)
        ends = np.empty(n, dtype=np.int64)
        for idx, chunk in enumerate(self.chunks):
            starts[idx] = chunk.start
            ends[idx] = chunk.end
        return starts, ends


@dataclass(frozen=True)
class CostBalancedResult:
    """Result returned by :func:`run_cost_balanced`."""

    partition: CostPartition
    results: tuple[Any, ...]
    wall_ms: float
    workers: int


# ---------------------------------------------------------------------------
# Compiled Loopty Kernels (Lazy, Zero Top-Level Heavy Imports)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
@no_type_check
def _cost_partition_kernels() -> dict[str, Any]:
    """Lazily define and cache the prefix-sum and binary-search ``@kernel``s."""
    import numpy as np

    from loopty import Arr, DType, Fin, dims, kernel

    T = DType("T", default=np.float64, kind=None)
    n, n_cuts = dims("n n_cuts")

    @kernel
    def cost_prefix_sum(
        costs: Arr[Fin[n], T],
        prefix: Arr[Fin[n + 1], T],
    ):
        """Exclusive prefix sum writing ``n + 1`` cumulative cost offsets."""
        prefix[0] = 0
        for i in costs.dom:
            prefix[i + 1] = prefix[i] + costs[i]

    @kernel(non_polyhedral=True)
    def cost_search_boundaries(
        prefix: Arr[Fin[n + 1], np.float64],
        targets: Arr[Fin[n_cuts], np.float64],
        bounds: Arr[Fin[n_cuts], np.int64],
    ):
        """Binary-search nearest monotone split index in ``prefix`` per target."""
        n_items = prefix.dom.size - 1
        for k in range(targets.dom.size):
            tgt = targets[k]
            lo = 0
            hi = n_items
            while lo < hi:
                mid = (lo + hi) // 2
                if prefix[mid] < tgt:
                    lo = mid + 1
                else:
                    hi = mid
            if lo > 0:
                if (prefix[lo] - tgt) > (tgt - prefix[lo - 1]):
                    lo = lo - 1
            bounds[k] = lo

    @kernel(non_polyhedral=True)
    def cost_greedy_boundaries(
        prefix: Arr[Fin[n + 1], np.float64],
        max_cost: np.float64,
        cuts: Arr[Fin[n + 1], np.int64],
        n_out: Arr[Fin[1], np.int64],
    ):
        """Greedy max-cost partitioning using prefix-sum binary search."""
        n_items = prefix.dom.size - 1
        cur = 0
        k = 0
        cuts[0] = 0
        while cur < n_items:
            limit = prefix[cur] + max_cost
            lo = cur + 1
            hi = n_items + 1
            while lo < hi:
                mid = (lo + hi) // 2
                if prefix[mid] <= limit:
                    lo = mid + 1
                else:
                    hi = mid
            nxt = lo - 1
            if nxt <= cur:
                nxt = cur + 1
            k = k + 1
            cuts[k] = nxt
            cur = nxt
        n_out[0] = k

    return {
        "cost_prefix_sum": cost_prefix_sum,
        "cost_search_boundaries": cost_search_boundaries,
        "cost_greedy_boundaries": cost_greedy_boundaries,
    }


@lru_cache(maxsize=8)
def _compiled_prefix_kernel(dtype_name: str) -> Any:
    import numpy as np

    from loopty import Schedule

    dt = np.int64 if dtype_name == "int64" else np.float64
    knl = _cost_partition_kernels()["cost_prefix_sum"][dt]
    return Schedule(knl, target="c").compile_c()


@lru_cache(maxsize=2)
def _compiled_search_kernel() -> Any:
    from loopty import Schedule

    knl = _cost_partition_kernels()["cost_search_boundaries"]
    return Schedule(knl, target="c").compile_c()


@lru_cache(maxsize=2)
def _compiled_greedy_kernel() -> Any:
    from loopty import Schedule

    knl = _cost_partition_kernels()["cost_greedy_boundaries"]
    return Schedule(knl, target="c").compile_c()


# ---------------------------------------------------------------------------
# Partition Verification (Exact Disjoint Cover Ledger Fact)
# ---------------------------------------------------------------------------


def _verify_cost_partition(
    chunks: tuple[CostChunk, ...],
    total_items: int,
    total_cost: int | float,
    *,
    is_int_cost: bool,
) -> Any:
    """Verify exact contiguous disjoint cover of ``[0, total_items)``."""
    from lanky.ledger import Fact, Status, fact_id

    if total_items == 0:
        if chunks:
            raise ValueError(
                f"expected 0 chunks for empty domain [0, 0), got {len(chunks)}"
            )
    else:
        if not chunks:
            raise ValueError(
                f"empty partition for non-empty domain [0, {total_items})"
            )
        if chunks[0].start != 0:
            raise ValueError(
                f"partition must start at 0, got {chunks[0].start}"
            )
        cursor = 0
        for idx, chunk in enumerate(chunks):
            if chunk.start != cursor:
                raise ValueError(
                    f"chunk {idx}: gap or overlap at {chunk.start} (expected {cursor})"
                )
            cursor = chunk.end
        if cursor != total_items:
            raise ValueError(
                f"partition must end at {total_items}, got {cursor}"
            )
        cost_sum = sum(c.cost for c in chunks)
        if is_int_cost:
            if int(cost_sum) != int(total_cost):
                raise ValueError(
                    f"partition cost sum {cost_sum} != total cost {total_cost}"
                )
        else:
            tol = max(1e-9, 1e-9 * abs(float(total_cost)))
            if abs(float(cost_sum) - float(total_cost)) > tol:
                raise ValueError(
                    f"partition cost sum {cost_sum!r} != total cost {total_cost!r}"
                )

    return Fact(
        id=fact_id(
            "cost-partition",
            "cost_partition",
            detail=f"N={total_items}:chunks={len(chunks)}",
        ),
        kind="cost-partition",
        statement=(
            f"cost partition of {len(chunks)} chunk(s) covers [0, {total_items}) "
            f"disjointly with total_cost={total_cost}"
        ),
        term=None,
        status=Status.DECIDED,
        decided_by="interval_arithmetic",
        provenance={
            "verifier": "interval_arithmetic",
            "disjoint": True,
            "full_coverage": True,
            "n_chunks": len(chunks),
            "total_items": total_items,
            "total_cost": float(total_cost),
        },
        owner="cost_partition",
    )


# ---------------------------------------------------------------------------
# Public Partitioning & Cost-Balanced Execution APIs
# ---------------------------------------------------------------------------


def partition_by_cost(
    costs: Any,
    n_chunks: int | None = None,
    *,
    max_cost_per_chunk: int | float | None = None,
    drop_empty: bool = True,
    verify: bool = True,
    target: str = "c",
) -> CostPartition:
    """Partition ``[0, len(costs))`` into cost-balanced ``[start, end)`` chunks.

    Computes cumulative work via the compiled Loopty :data:`cost_prefix_sum`
    kernel and locates split indices via compiled prefix-sum binary search
    (:data:`cost_search_boundaries` for fixed ``n_chunks``, or
    :data:`cost_greedy_boundaries` for ``max_cost_per_chunk``) with zero
    per-item Python loops.

    Parameters
    ----------
    costs:
        1D array-like of non-negative finite per-item work estimates (e.g.,
        CSR row degrees ``row_ptr[1:] - row_ptr[:-1]``, leaf particle counts,
        or variable sequence lengths).
    n_chunks:
        Target number of cost-balanced chunks (mutually exclusive with
        ``max_cost_per_chunk``).
    max_cost_per_chunk:
        Upper cost threshold per chunk for greedy prefix-sum binary-search
        chunking. Any single item whose individual cost exceeds
        ``max_cost_per_chunk`` is isolated in its own singleton chunk.
    drop_empty:
        When ``True`` (default), omit empty ``[s, s)`` chunks (e.g. when
        ``n_chunks > len(costs)`` or a single heavy item dominates).
    verify:
        When ``True`` (default), verify disjoint cover and cost conservation
        and attach a :class:`lanky.ledger.Fact` on :attr:`CostPartition.fact`.
    target:
        ``"c"`` (default, compiled Loopty C99 kernels) or ``"native"``
        (direct Python/NumPy execution of the same Loopty ``@kernel``s).
    """
    import numpy as np

    if (n_chunks is None) == (max_cost_per_chunk is None):
        raise ValueError(
            "partition_by_cost() requires exactly one of n_chunks or "
            "max_cost_per_chunk"
        )
    if target not in ("c", "native"):
        raise ValueError(
            f"partition_by_cost() target must be 'c' or 'native', got {target!r}"
        )

    eff_n_chunks: int | None = None
    eff_max_cost: float | None = None
    if n_chunks is not None:
        eff_n_chunks = _require_pos_int(n_chunks, "n_chunks")
    else:
        assert max_cost_per_chunk is not None
        if isinstance(max_cost_per_chunk, bool) or not isinstance(
            max_cost_per_chunk, int | float
        ):
            raise TypeError(
                "max_cost_per_chunk must be a positive finite number, "
                f"got {type(max_cost_per_chunk).__name__}"
            )
        eff_max_cost = float(max_cost_per_chunk)
        if not math.isfinite(eff_max_cost) or eff_max_cost <= 0.0:
            raise ValueError(
                "max_cost_per_chunk must be positive and finite, "
                f"got {max_cost_per_chunk!r}"
            )

    raw = np.asarray(costs)
    if raw.ndim != 1:
        raise ValueError(
            f"partition_by_cost() expects a 1D costs array, got shape {raw.shape}"
        )
    is_int_cost = raw.dtype.kind in ("i", "u", "b")
    arr = np.ascontiguousarray(raw, dtype=np.int64 if is_int_cost else np.float64)
    n_items = int(arr.shape[0])

    if n_items > 0:
        if not is_int_cost and not bool(np.all(np.isfinite(arr))):
            raise ValueError("partition_by_cost() costs must be finite")
        if bool(np.any(arr < 0)):
            raise ValueError("partition_by_cost() costs must be non-negative")

    if n_items == 0:
        zero_cost: int | float = 0 if is_int_cost else 0.0
        fact = (
            _verify_cost_partition((), 0, zero_cost, is_int_cost=is_int_cost)
            if verify
            else None
        )
        return CostPartition(
            chunks=(),
            total_items=0,
            total_cost=0 if is_int_cost else 0.0,
            fact=fact,
        )

    # 1. Exclusive prefix sum via compiled Loopty @kernel.
    prefix = np.empty(n_items + 1, dtype=arr.dtype)
    if target == "c":
        fn_prefix = _compiled_prefix_kernel("int64" if is_int_cost else "float64")
        fn_prefix(arr, prefix)
    else:
        knl_prefix = _cost_partition_kernels()["cost_prefix_sum"][
            np.int64 if is_int_cost else np.float64
        ]
        knl_prefix(arr, prefix)

    total_cost: int | float = (
        int(prefix[n_items]) if is_int_cost else float(prefix[n_items])
    )
    prefix_f64 = (
        prefix
        if not is_int_cost
        else np.ascontiguousarray(prefix, dtype=np.float64)
    )

    # 2. Boundary computation via compiled Loopty binary-search @kernel.
    if eff_n_chunks is not None:
        k_req = eff_n_chunks
        if k_req == 1:
            boundaries = [0, n_items]
        elif float(total_cost) == 0.0:
            # All-zero costs: fall back to balanced uniform index partition.
            boundaries = [(j * n_items) // k_req for j in range(k_req + 1)]
        else:
            n_cuts = k_req - 1
            scale = float(total_cost) / float(k_req)
            targets = np.ascontiguousarray(
                np.arange(1, k_req, dtype=np.float64) * scale,
                dtype=np.float64,
            )
            inner_bounds = np.empty(n_cuts, dtype=np.int64)
            if target == "c":
                _compiled_search_kernel()(prefix_f64, targets, inner_bounds)
            else:
                _cost_partition_kernels()["cost_search_boundaries"](
                    prefix_f64, targets, inner_bounds
                )
            boundaries = [0, *(int(v) for v in inner_bounds.tolist()), n_items]
    else:
        assert eff_max_cost is not None
        cuts_buf = np.empty(n_items + 1, dtype=np.int64)
        n_out = np.zeros(1, dtype=np.int64)
        if target == "c":
            _compiled_greedy_kernel()(
                prefix_f64, np.float64(eff_max_cost), cuts_buf, n_out
            )
        else:
            _cost_partition_kernels()["cost_greedy_boundaries"](
                prefix_f64, np.float64(eff_max_cost), cuts_buf, n_out
            )
        n_found = int(n_out[0])
        boundaries = [int(v) for v in cuts_buf[: n_found + 1].tolist()]

    # 3. Assemble CostChunk sequence (O(n_chunks), never O(n_items)).
    chunks_list: list[CostChunk] = []
    for idx in range(len(boundaries) - 1):
        s = boundaries[idx]
        e = boundaries[idx + 1]
        if drop_empty and s == e:
            continue
        chunk_cost: int | float = (
            int(prefix[e] - prefix[s])
            if is_int_cost
            else float(prefix[e] - prefix[s])
        )
        chunks_list.append(
            CostChunk(
                chunk_id=len(chunks_list),
                start=s,
                end=e,
                cost=chunk_cost,
            )
        )
    chunks_tuple = tuple(chunks_list)

    fact = (
        _verify_cost_partition(
            chunks_tuple, n_items, total_cost, is_int_cost=is_int_cost
        )
        if verify
        else None
    )
    return CostPartition(
        chunks=chunks_tuple,
        total_items=n_items,
        total_cost=total_cost,
        fact=fact,
    )


def run_cost_balanced(
    fn: Callable[..., Any],
    costs: Any,
    n_chunks: int | None = None,
    *,
    max_cost_per_chunk: int | float | None = None,
    workers: int | None = None,
    partition: CostPartition | None = None,
    pass_chunk: bool = False,
    verify: bool = True,
    target: str = "c",
) -> CostBalancedResult:
    """Execute ``fn`` across cost-balanced chunks sequentially or on threads.

    Parameters
    ----------
    fn:
        Callable invoked once per non-empty chunk as ``fn(start, end)`` (or
        ``fn(chunk)`` when ``pass_chunk=True``). Compiled Loopty C99 kernels
        release the Python GIL during native execution, enabling true
        multi-threaded speedup across balanced chunks.
    costs:
        1D array-like of non-negative per-item work costs (ignored if
        ``partition`` is supplied).
    n_chunks:
        Target number of cost-balanced chunks (defaults to ``workers`` or
        CPU count when neither ``n_chunks``, ``max_cost_per_chunk``, nor
        ``partition`` is provided).
    max_cost_per_chunk:
        Optional upper cost threshold per chunk (mutually exclusive with
        ``n_chunks``).
    workers:
        Number of worker threads (``1`` runs inline without creating a thread
        pool; ``None`` uses ``min(len(part), os.cpu_count() or 1)``).
    partition:
        Optional pre-computed :class:`CostPartition` to reuse across calls.
    pass_chunk:
        When ``True``, pass each :class:`CostChunk` object directly to ``fn``
        instead of ``(chunk.start, chunk.end)``.
    verify:
        Forwarded to :func:`partition_by_cost` when computing a partition.
    target:
        Forwarded to :func:`partition_by_cost` (``"c"`` or ``"native"``).
    """
    if workers is not None:
        eff_workers_req = _require_pos_int(workers, "workers")
    else:
        eff_workers_req = None

    if partition is None:
        if n_chunks is None and max_cost_per_chunk is None:
            default_chunks = (
                eff_workers_req
                if eff_workers_req is not None
                else max(1, os.cpu_count() or 1)
            )
            part = partition_by_cost(
                costs,
                n_chunks=default_chunks,
                drop_empty=True,
                verify=verify,
                target=target,
            )
        else:
            part = partition_by_cost(
                costs,
                n_chunks=n_chunks,
                max_cost_per_chunk=max_cost_per_chunk,
                drop_empty=True,
                verify=verify,
                target=target,
            )
    else:
        part = partition

    if len(part) == 0:
        return CostBalancedResult(
            partition=part,
            results=(),
            wall_ms=0.0,
            workers=1,
        )

    eff_workers = (
        min(len(part), max(1, os.cpu_count() or 1))
        if eff_workers_req is None
        else min(eff_workers_req, len(part))
    )

    def _invoke(chunk: CostChunk) -> Any:
        return fn(chunk) if pass_chunk else fn(chunk.start, chunk.end)

    t0 = time.perf_counter()
    if eff_workers <= 1 or len(part) <= 1:
        outputs = tuple(_invoke(c) for c in part)
        used_workers = 1
    else:
        with ThreadPoolExecutor(max_workers=eff_workers) as pool:
            outputs = tuple(pool.map(_invoke, part))
        used_workers = eff_workers
    wall_ms = (time.perf_counter() - t0) * 1000.0
    return CostBalancedResult(
        partition=part,
        results=outputs,
        wall_ms=wall_ms,
        workers=used_workers,
    )


def __getattr__(name: str) -> Any:
    if name in _KERNEL_NAMES:
        return _cost_partition_kernels()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
