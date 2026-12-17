"""Public stdlib re-exports of :mod:`loopty.algorithms`."""

from __future__ import annotations

from loopty.algorithms import (
    _CL_CACHE,
    compact,
    compact_indices,
    csr_bin,
    last_event,
    lower_bound,
    radix_sort_pairs,
    scan_sum,
    segmented_sort,
    unique_sorted,
)

__all__ = [
    "compact",
    "compact_indices",
    "csr_bin",
    "last_event",
    "lower_bound",
    "radix_sort_pairs",
    "scan_sum",
    "segmented_sort",
    "unique_sorted",
]
_ = _CL_CACHE
