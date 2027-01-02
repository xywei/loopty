# ruff: noqa: F821
# mypy: disable-error-code="type-arg,valid-type"
# pyright: reportInvalidTypeArguments=false, reportInvalidTypeForm=false
# pyright: reportUnboundVariable=false, reportAttributeAccessIssue=false
"""Verified parallel key-value radix sort, stream compaction, and CSR binning.

Every kernel uses symbolic ``Dim`` axes, dtype polymorphism where appropriate
(``K = DType("K", default=np.uint32, kind="integer")`` and
``V = DType("V", default=np.int32, kind=None)``), body-local ``Arr[...]``
temporaries only (zero ``Scratch`` params), ``0 REFUTED`` obligations under
``IslOracle()``, ``0`` ``lint_numerics`` cancellation findings, and lazy
``@lru_cache`` construction with zero heavy top-level imports.

Primitives (``@kernel``):
- ``mask_to_flags``: Convert integer/boolean mask to ``{0, 1}`` ``int32`` flags.
- ``exclusive_scan_plus_one``: Exclusive prefix sum producing length ``n + 1``
  offsets (with total count in ``row_ptr[n]``).
- ``compact_dst_indices``: Map exclusive offsets into in-bounds ``[0, m)``
  scatter slots for active entries.
- ``compact_scatter_indices``: Scatter active source indices into dense output.
- ``compact_scatter_values``: Polymorphic scatter of active values into dense
  output.
- ``csr_bin_counts``: Count item occurrences per bin in ``[0, n_bins)``.
- ``csr_bin_positions``: Assign stable CSR permutation slot ``dst_pos[i]``.
- ``scatter_indices_by_pos``: ``Fin[n]``-discharged permutation scatter
  ``col_idx[dst_pos[i]] = i``.
- ``extract_radix_digits``: Polymorphic 8-bit radix digit extraction supporting
  unsigned and signed (sign-bit XOR) ``uint32`` / ``uint64`` / ``int32`` /
  ``int64`` keys.
- ``radix_block_histogram``: Parallel per-block 256-bin radix histogram.
- ``radix_scan_histograms``: Global exclusive prefix scan across
  ``(n_blocks, 256)`` histograms for race-free stable block offsets.
- ``radix_block_positions``: Parallel per-block stable scatter position
  assignment using private per-block cursors.
- ``scatter_pairs``: ``Fin[n]``-discharged polymorphic key-value scatter
  ``(keys_in, vals_in) -> (keys_out, vals_out)``.

Checked schedule factories & ``StageBundle`` builders:
- ``schedule_mask_to_flags``
- ``schedule_exclusive_scan_plus_one``
- ``schedule_compact_dst_indices``
- ``schedule_compact_scatter_indices``
- ``schedule_compact_scatter_values``
- ``schedule_csr_bin_counts``
- ``schedule_csr_bin_positions``
- ``schedule_scatter_indices_by_pos``
- ``schedule_extract_radix_digits``
- ``schedule_radix_block_histogram``
- ``schedule_radix_scan_histograms``
- ``schedule_radix_block_positions``
- ``schedule_scatter_pairs``
- ``compact_bundle``
- ``csr_bin_bundle``
- ``radix_sort_bundle``

High-level verified entry points:
- ``compact_indices(mask, *, target="c", return_count=False)``
- ``compact(values, mask, *, target="c", return_count=False)``
- ``csr_bin(keys, n_bins, *, target="c")``
- ``radix_sort_pairs(keys, values=None, *, target="c")``
"""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING, Any, no_type_check

if TYPE_CHECKING:
    from loopty.pipeline.cost_partition import (
        CostBalancedResult as CostBalancedResult,
    )
    from loopty.pipeline.cost_partition import (
        CostChunk as CostChunk,
    )
    from loopty.pipeline.cost_partition import (
        CostPartition as CostPartition,
    )
    from loopty.pipeline.cost_partition import (
        partition_by_cost as partition_by_cost,
    )
    from loopty.pipeline.cost_partition import (
        run_cost_balanced as run_cost_balanced,
    )

    compact_dst_indices: Any
    compact_scatter_indices: Any
    compact_scatter_values: Any
    csr_bin_counts: Any
    csr_bin_positions: Any
    exclusive_scan_plus_one: Any
    extract_radix_digits: Any
    mask_to_flags: Any
    radix_block_histogram: Any
    radix_block_positions: Any
    radix_scan_histograms: Any
    scatter_indices_by_pos: Any
    scatter_pairs: Any

#: Elements processed per parallel block in tiled radix sort.
RADIX_BLOCK_SIZE: int = 4096

#: Supported integer key dtype names for :func:`radix_sort_pairs`.
SUPPORTED_KEY_DTYPE_NAMES: frozenset[str] = frozenset(
    {"uint32", "uint64", "int32", "int64"}
)

#: Supported payload dtype names for :func:`radix_sort_pairs`.
SUPPORTED_PAYLOAD_DTYPE_NAMES: frozenset[str] = frozenset({"int32", "int64"})

__all__ = [
    "RADIX_BLOCK_SIZE",
    "SUPPORTED_KEY_DTYPE_NAMES",
    "SUPPORTED_PAYLOAD_DTYPE_NAMES",
    "CostBalancedResult",
    "CostChunk",
    "CostPartition",
    "compact",
    "compact_bundle",
    "compact_dst_indices",
    "compact_indices",
    "compact_scatter_indices",
    "compact_scatter_values",
    "csr_bin",
    "csr_bin_bundle",
    "csr_bin_counts",
    "csr_bin_positions",
    "exclusive_scan_plus_one",
    "extract_radix_digits",
    "mask_to_flags",
    "partition_by_cost",
    "radix_block_histogram",
    "radix_block_positions",
    "radix_scan_histograms",
    "radix_sort_bundle",
    "radix_sort_pairs",
    "run_cost_balanced",
    "scatter_indices_by_pos",
    "scatter_pairs",
    "schedule_compact_dst_indices",
    "schedule_compact_scatter_indices",
    "schedule_compact_scatter_values",
    "schedule_csr_bin_counts",
    "schedule_csr_bin_positions",
    "schedule_exclusive_scan_plus_one",
    "schedule_extract_radix_digits",
    "schedule_mask_to_flags",
    "schedule_radix_block_histogram",
    "schedule_radix_block_positions",
    "schedule_radix_scan_histograms",
    "schedule_scatter_indices_by_pos",
    "schedule_scatter_pairs",
]

_KERNEL_NAMES: frozenset[str] = frozenset(
    {
        "compact_dst_indices",
        "compact_scatter_indices",
        "compact_scatter_values",
        "csr_bin_counts",
        "csr_bin_positions",
        "exclusive_scan_plus_one",
        "extract_radix_digits",
        "mask_to_flags",
        "radix_block_histogram",
        "radix_block_positions",
        "radix_scan_histograms",
        "scatter_indices_by_pos",
        "scatter_pairs",
    }
)


def _normalize_schedule_target(target: Any) -> str:
    """Normalize string or ``CudaTarget``-like objects without eager imports."""
    if isinstance(target, str):
        return target
    if getattr(target, "language", None) == "cuda":
        arch = getattr(target, "arch", None)
        if isinstance(arch, str) and arch:
            return f"cuda:{arch}"
        return "cuda"
    return str(target)


def _is_gpu_target(target_name: str) -> bool:
    low = target_name.strip().lower()
    return low == "opencl" or low == "cuda" or low.startswith("cuda:")


def _is_openmp_cpu_target(target_name: str) -> bool:
    return target_name.strip().lower() == "c"


@lru_cache(maxsize=1)
@no_type_check
def _sort_csr_kernels() -> dict[str, Any]:
    """Lazily define and cache the compaction, CSR, and radix-sort ``@kernel``s."""
    import numpy as np

    from loopty import Arr, DType, Fin, dims, kernel
    from loopty.math import bit_and, bit_xor, cast, rshift, where

    K = DType("K", default=np.uint32, kind="integer")
    V = DType("V", default=np.int32, kind=None)
    n, m, n_bins, n_blocks = dims("n m n_bins n_blocks")
    block_sz = RADIX_BLOCK_SIZE

    @kernel
    def mask_to_flags(
        mask: Arr[Fin[n], np.int32],
        flags: Arr[Fin[n], np.int32],
    ):
        """Map arbitrary ``int32`` mask values to ``{0, 1}`` flags."""
        for i in mask.dom:
            flags[i] = where(mask[i] != np.int32(0), np.int32(1), np.int32(0))

    @kernel
    def exclusive_scan_plus_one(
        counts: Arr[Fin[n], np.int32],
        row_ptr: Arr[Fin[n + 1], np.int32],
    ):
        """Exclusive prefix sum writing ``n + 1`` offsets with total at ``n``."""
        row_ptr[0] = np.int32(0)
        for i in counts.dom:
            row_ptr[i + 1] = row_ptr[i] + counts[i]

    @kernel
    def compact_dst_indices(
        mask: Arr[Fin[n], np.int32],
        offsets: Arr[Fin[n + 1], np.int32],
        dst_idx: Arr[Fin[n], np.int32],
    ):
        """Select scatter slot ``offsets[i]`` for active items and ``0`` otherwise."""
        for i in mask.dom:
            dst_idx[i] = where(mask[i] != np.int32(0), offsets[i], np.int32(0))

    @kernel
    def compact_scatter_indices(
        mask: Arr[Fin[n], np.int32],
        dst_idx: Arr[Fin[n], Fin[m]],
        out_indices: Arr[Fin[m], np.int32],
    ):
        """Scatter active source indices into dense ``out_indices``."""
        for i in mask.dom:
            if mask[i] != np.int32(0):
                out_indices[dst_idx[i]] = i

    @kernel
    def compact_scatter_values(
        values: Arr[Fin[n], V],
        mask: Arr[Fin[n], np.int32],
        dst_idx: Arr[Fin[n], Fin[m]],
        out_values: Arr[Fin[m], V],
    ):
        """Scatter active elements of ``values`` into dense ``out_values``."""
        for i in values.dom:
            if mask[i] != np.int32(0):
                out_values[dst_idx[i]] = values[i]

    @kernel
    def csr_bin_counts(
        keys: Arr[Fin[n], Fin[n_bins]],
        counts: Arr[Fin[n_bins], np.int32],
    ):
        """Count occurrences of each bin key in ``[0, n_bins)``."""
        for b in counts.dom:
            counts[b] = np.int32(0)
        for i in keys.dom:
            counts[keys[i]] = counts[keys[i]] + np.int32(1)

    @kernel
    def csr_bin_positions(
        keys: Arr[Fin[n], Fin[n_bins]],
        row_ptr: Arr[Fin[n_bins + 1], np.int32],
        dst_pos: Arr[Fin[n], np.int32],
    ):
        """Compute stable CSR scatter destination ``dst_pos[i]`` for each item."""
        cursor: Arr[Fin[n_bins], np.int32]
        for b in cursor.dom:
            cursor[b] = row_ptr[b]
        for i in keys.dom:
            dst_pos[i] = cursor[keys[i]]
            cursor[keys[i]] = cursor[keys[i]] + np.int32(1)

    @kernel
    def scatter_indices_by_pos(
        dst_pos: Arr[Fin[n], Fin[n]],
        col_idx: Arr[Fin[n], np.int32],
    ):
        """Verified ``Fin[n]``-bounded scatter ``col_idx[dst_pos[i]] = i``."""
        for i in dst_pos.dom:
            col_idx[dst_pos[i]] = i

    @kernel
    def extract_radix_digits(
        keys: Arr[Fin[n], K],
        shift: K,
        mask_ff: K,
        xor_mask: K,
        digits: Arr[Fin[n], np.int32],
    ):
        """Extract 8-bit radix digits ``((key >> shift) & 0xFF) ^ xor_mask``."""
        for i in keys.dom:
            digits[i] = cast(
                bit_xor(bit_and(rshift(keys[i], shift), mask_ff), xor_mask),
                np.int32,
            )

    @kernel
    def radix_block_histogram(
        digits: Arr[Fin[n], Fin[256]],
        hist: Arr[Fin[n_blocks], Fin[256], np.int32],
    ):
        """Parallel per-block 256-bin histogram over ``RADIX_BLOCK_SIZE`` chunks."""
        for b in hist.dom:
            for d in Fin.loop(256):
                hist[b, d] = np.int32(0)
            for ti in Fin.loop(block_sz):
                t = b * block_sz + ti
                if t < digits.dom.size:
                    hist[b, digits[t]] = hist[b, digits[t]] + np.int32(1)

    @kernel
    def radix_scan_histograms(
        hist: Arr[Fin[n_blocks], Fin[256], np.int32],
        offsets: Arr[Fin[n_blocks], Fin[256], np.int32],
    ):
        """Exclusive prefix scan across ``(digit, block)`` for stable global offsets."""
        running: Arr[Fin[1], np.int32]
        running[0] = np.int32(0)
        for d in Fin.loop(256):
            for b in hist.dom:
                offsets[b, d] = running[0]
                running[0] = running[0] + hist[b, d]

    @kernel
    def radix_block_positions(
        digits: Arr[Fin[n], Fin[256]],
        offsets: Arr[Fin[n_blocks], Fin[256], np.int32],
        dst_pos: Arr[Fin[n], np.int32],
    ):
        """Parallel per-block stable scatter slot assignment via private cursors."""
        cursor: Arr[Fin[n_blocks], Fin[256], np.int32]
        for b in cursor.dom:
            for d in Fin.loop(256):
                cursor[b, d] = offsets[b, d]
            for ti in Fin.loop(block_sz):
                t = b * block_sz + ti
                if t < digits.dom.size:
                    dst_pos[t] = cursor[b, digits[t]]
                    cursor[b, digits[t]] = cursor[b, digits[t]] + np.int32(1)

    @kernel
    def scatter_pairs(
        keys_in: Arr[Fin[n], K],
        vals_in: Arr[Fin[n], V],
        dst_pos: Arr[Fin[n], Fin[n]],
        keys_out: Arr[Fin[n], K],
        vals_out: Arr[Fin[n], V],
    ):
        """Verified ``Fin[n]``-bounded key-value permutation scatter."""
        for i in keys_in.dom:
            keys_out[dst_pos[i]] = keys_in[i]
            vals_out[dst_pos[i]] = vals_in[i]

    return {
        "compact_dst_indices": compact_dst_indices,
        "compact_scatter_indices": compact_scatter_indices,
        "compact_scatter_values": compact_scatter_values,
        "csr_bin_counts": csr_bin_counts,
        "csr_bin_positions": csr_bin_positions,
        "exclusive_scan_plus_one": exclusive_scan_plus_one,
        "extract_radix_digits": extract_radix_digits,
        "mask_to_flags": mask_to_flags,
        "radix_block_histogram": radix_block_histogram,
        "radix_block_positions": radix_block_positions,
        "radix_scan_histograms": radix_scan_histograms,
        "scatter_indices_by_pos": scatter_indices_by_pos,
        "scatter_pairs": scatter_pairs,
    }


def _schedule_parallel_1d(
    knl: Any,
    axis_name: str,
    target: Any,
    *,
    parallel: bool = True,
    block_size: int = 128,
) -> Any:
    """Build a checked 1D CPU/GPU schedule parallelizing ``axis_name``."""
    from loopty import Schedule

    tgt = _normalize_schedule_target(target)
    sched = Schedule(knl, target=tgt)
    axis = getattr(knl, axis_name)
    if _is_gpu_target(tgt):
        return sched.parallel_for(axis, local_size=block_size)
    if parallel and _is_openmp_cpu_target(tgt):
        return sched.parallel(axis)
    return sched


def schedule_mask_to_flags(
    kernel: Any = None,
    target: Any = "c",
    *,
    parallel: bool = True,
    block_size: int = 128,
) -> Any:
    """Build a checked CPU/GPU ``Schedule`` for ``mask_to_flags``."""
    knl = _sort_csr_kernels()["mask_to_flags"] if kernel is None else kernel
    return _schedule_parallel_1d(
        knl, "i", target, parallel=parallel, block_size=block_size
    )


def schedule_exclusive_scan_plus_one(
    kernel: Any = None,
    target: Any = "c",
) -> Any:
    """Build a checked ``Schedule`` for ``exclusive_scan_plus_one``."""
    from loopty import Schedule

    knl = _sort_csr_kernels()["exclusive_scan_plus_one"] if kernel is None else kernel
    return Schedule(knl, target=_normalize_schedule_target(target))


def schedule_compact_dst_indices(
    kernel: Any = None,
    target: Any = "c",
    *,
    parallel: bool = True,
    block_size: int = 128,
) -> Any:
    """Build a checked CPU/GPU ``Schedule`` for ``compact_dst_indices``."""
    knl = _sort_csr_kernels()["compact_dst_indices"] if kernel is None else kernel
    return _schedule_parallel_1d(
        knl, "i", target, parallel=parallel, block_size=block_size
    )


def schedule_compact_scatter_indices(
    kernel: Any = None,
    target: Any = "c",
) -> Any:
    """Build a checked ``Schedule`` for ``compact_scatter_indices``."""
    from loopty import Schedule

    knl = _sort_csr_kernels()["compact_scatter_indices"] if kernel is None else kernel
    return Schedule(knl, target=_normalize_schedule_target(target))


def schedule_compact_scatter_values(
    kernel: Any = None,
    target: Any = "c",
) -> Any:
    """Build a checked ``Schedule`` for ``compact_scatter_values``."""
    from loopty import Schedule

    knl = _sort_csr_kernels()["compact_scatter_values"] if kernel is None else kernel
    return Schedule(knl, target=_normalize_schedule_target(target))


def schedule_csr_bin_counts(
    kernel: Any = None,
    target: Any = "c",
) -> Any:
    """Build a checked ``Schedule`` for ``csr_bin_counts``."""
    from loopty import Schedule

    knl = _sort_csr_kernels()["csr_bin_counts"] if kernel is None else kernel
    return Schedule(knl, target=_normalize_schedule_target(target))


def schedule_csr_bin_positions(
    kernel: Any = None,
    target: Any = "c",
) -> Any:
    """Build a checked ``Schedule`` for ``csr_bin_positions``."""
    from loopty import Schedule

    knl = _sort_csr_kernels()["csr_bin_positions"] if kernel is None else kernel
    return Schedule(knl, target=_normalize_schedule_target(target))


def schedule_scatter_indices_by_pos(
    kernel: Any = None,
    target: Any = "c",
) -> Any:
    """Build a checked ``Schedule`` for ``scatter_indices_by_pos``."""
    from loopty import Schedule

    knl = _sort_csr_kernels()["scatter_indices_by_pos"] if kernel is None else kernel
    return Schedule(knl, target=_normalize_schedule_target(target))


def schedule_extract_radix_digits(
    kernel: Any = None,
    target: Any = "c",
    *,
    parallel: bool = True,
    block_size: int = 128,
) -> Any:
    """Build a checked CPU/GPU ``Schedule`` for ``extract_radix_digits``."""
    knl = _sort_csr_kernels()["extract_radix_digits"] if kernel is None else kernel
    return _schedule_parallel_1d(
        knl, "i", target, parallel=parallel, block_size=block_size
    )


def schedule_radix_block_histogram(
    kernel: Any = None,
    target: Any = "c",
    *,
    parallel: bool = True,
    block_size: int = 64,
) -> Any:
    """Build a checked CPU/GPU ``Schedule`` for ``radix_block_histogram``."""
    knl = _sort_csr_kernels()["radix_block_histogram"] if kernel is None else kernel
    return _schedule_parallel_1d(
        knl, "b", target, parallel=parallel, block_size=block_size
    )


def schedule_radix_scan_histograms(
    kernel: Any = None,
    target: Any = "c",
) -> Any:
    """Build a checked ``Schedule`` for ``radix_scan_histograms``."""
    from loopty import Schedule

    knl = _sort_csr_kernels()["radix_scan_histograms"] if kernel is None else kernel
    return Schedule(knl, target=_normalize_schedule_target(target))


def schedule_radix_block_positions(
    kernel: Any = None,
    target: Any = "c",
    *,
    parallel: bool = True,
    block_size: int = 64,
) -> Any:
    """Build a checked CPU/GPU ``Schedule`` for ``radix_block_positions``."""
    knl = _sort_csr_kernels()["radix_block_positions"] if kernel is None else kernel
    return _schedule_parallel_1d(
        knl, "b", target, parallel=parallel, block_size=block_size
    )


def schedule_scatter_pairs(
    kernel: Any = None,
    target: Any = "c",
) -> Any:
    """Build a checked ``Schedule`` for ``scatter_pairs``."""
    from loopty import Schedule

    knl = _sort_csr_kernels()["scatter_pairs"] if kernel is None else kernel
    return Schedule(knl, target=_normalize_schedule_target(target))


# ---------------------------------------------------------------------------
# StageBundle Builders
# ---------------------------------------------------------------------------


def compact_bundle(
    *,
    value_dtype: Any = None,
    target: Any = "c",
    parallel: bool = True,
    name: str = "compact_stages",
    openmp: bool = True,
    check_cancellation: bool = True,
    **bundle_kwargs: Any,
) -> Any:
    """Build a single-``.so`` :class:`loopty.StageBundle` for stream compaction."""
    import numpy as np

    from loopty import StageBundle

    kernels = _sort_csr_kernels()
    stages: dict[str, Any] = {
        "mask_to_flags": schedule_mask_to_flags(
            kernels["mask_to_flags"], target=target, parallel=parallel
        ),
        "exclusive_scan_plus_one": schedule_exclusive_scan_plus_one(
            kernels["exclusive_scan_plus_one"], target=target
        ),
        "compact_dst_indices": schedule_compact_dst_indices(
            kernels["compact_dst_indices"], target=target, parallel=parallel
        ),
        "compact_scatter_indices": schedule_compact_scatter_indices(
            kernels["compact_scatter_indices"], target=target
        ),
    }
    if value_dtype is not None:
        v_dt = np.dtype(value_dtype).type
        stages["compact_scatter_values"] = schedule_compact_scatter_values(
            kernels["compact_scatter_values"][v_dt], target=target
        )
    return StageBundle(
        stages,
        name=name,
        openmp=openmp,
        check_cancellation=check_cancellation,
        **bundle_kwargs,
    )


def csr_bin_bundle(
    *,
    target: Any = "c",
    parallel: bool = True,
    name: str = "csr_bin_stages",
    openmp: bool = True,
    check_cancellation: bool = True,
    **bundle_kwargs: Any,
) -> Any:
    """Build a single-``.so`` :class:`loopty.StageBundle` for CSR binning."""
    from loopty import StageBundle

    kernels = _sort_csr_kernels()
    stages = {
        "csr_bin_counts": schedule_csr_bin_counts(
            kernels["csr_bin_counts"], target=target
        ),
        "exclusive_scan_plus_one": schedule_exclusive_scan_plus_one(
            kernels["exclusive_scan_plus_one"], target=target
        ),
        "csr_bin_positions": schedule_csr_bin_positions(
            kernels["csr_bin_positions"], target=target
        ),
        "scatter_indices_by_pos": schedule_scatter_indices_by_pos(
            kernels["scatter_indices_by_pos"], target=target
        ),
    }
    return StageBundle(
        stages,
        name=name,
        openmp=openmp,
        check_cancellation=check_cancellation,
        **bundle_kwargs,
    )


def radix_sort_bundle(
    *,
    key_dtype: Any = None,
    payload_dtype: Any = None,
    target: Any = "c",
    parallel: bool = True,
    name: str = "radix_sort_stages",
    openmp: bool = True,
    check_cancellation: bool = True,
    **bundle_kwargs: Any,
) -> Any:
    """Build a single-``.so`` :class:`loopty.StageBundle` for parallel radix sort."""
    import numpy as np

    from loopty import StageBundle

    k_dt = np.uint32 if key_dtype is None else np.dtype(key_dtype).type
    v_dt = np.int32 if payload_dtype is None else np.dtype(payload_dtype).type
    k_name = np.dtype(k_dt).name
    v_name = np.dtype(v_dt).name
    if k_name not in SUPPORTED_KEY_DTYPE_NAMES:
        raise TypeError(
            f"radix_sort_pairs supports key dtypes "
            f"{sorted(SUPPORTED_KEY_DTYPE_NAMES)}, got {k_name}"
        )
    if v_name not in SUPPORTED_PAYLOAD_DTYPE_NAMES:
        raise TypeError(
            f"radix_sort_pairs supports payload dtypes "
            f"{sorted(SUPPORTED_PAYLOAD_DTYPE_NAMES)}, got {v_name}"
        )

    kernels = _sort_csr_kernels()
    stages = {
        "extract_radix_digits": schedule_extract_radix_digits(
            kernels["extract_radix_digits"][k_dt], target=target, parallel=parallel
        ),
        "radix_block_histogram": schedule_radix_block_histogram(
            kernels["radix_block_histogram"], target=target, parallel=parallel
        ),
        "radix_scan_histograms": schedule_radix_scan_histograms(
            kernels["radix_scan_histograms"], target=target
        ),
        "radix_block_positions": schedule_radix_block_positions(
            kernels["radix_block_positions"], target=target, parallel=parallel
        ),
        "scatter_pairs": schedule_scatter_pairs(
            kernels["scatter_pairs"][k_dt, v_dt], target=target
        ),
    }
    return StageBundle(
        stages,
        name=name,
        openmp=openmp,
        check_cancellation=check_cancellation,
        **bundle_kwargs,
    )


# ---------------------------------------------------------------------------
# Cached Compiled Runners & High-Level Verified Entry Points
# ---------------------------------------------------------------------------


@lru_cache(maxsize=16)
def _compiled_compact_bundle(value_dtype_name: str | None) -> Any:
    import numpy as np

    suffix = "idx" if value_dtype_name is None else value_dtype_name
    v_dt = None if value_dtype_name is None else np.dtype(value_dtype_name).type
    return compact_bundle(
        value_dtype=v_dt,
        target="c",
        name=f"loopty_compact_{suffix}",
    ).compile()


@lru_cache(maxsize=4)
def _compiled_csr_bin_bundle() -> Any:
    return csr_bin_bundle(target="c", name="loopty_csr_bin").compile()


@lru_cache(maxsize=16)
def _compiled_radix_bundle(key_dtype_name: str, payload_dtype_name: str) -> Any:
    import numpy as np

    return radix_sort_bundle(
        key_dtype=np.dtype(key_dtype_name).type,
        payload_dtype=np.dtype(payload_dtype_name).type,
        target="c",
        name=f"loopty_radix_{key_dtype_name}_{payload_dtype_name}",
    ).compile()


def _prepare_mask(mask: Any) -> Any:
    import numpy as np

    arr = np.asarray(mask)
    if arr.ndim != 1:
        raise ValueError(f"mask must be 1D, got shape {arr.shape}")
    if arr.dtype == np.bool_:
        return np.ascontiguousarray(arr.astype(np.int32))
    if arr.dtype.kind not in ("i", "u"):
        raise TypeError(f"mask must have bool or integer dtype, got {arr.dtype}")
    return np.ascontiguousarray((arr != 0).astype(np.int32))


def compact_indices(
    mask: Any,
    *,
    target: str = "c",
    return_count: bool = False,
) -> Any:
    """Compact active indices where ``mask[i] != 0`` in ascending order.

    Parameters
    ----------
    mask:
        1D boolean or integer array of length ``N``.
    target:
        ``"c"`` (compiled OpenMP ``StageBundle``, default) or ``"native"``
        (Python reference execution of the verified ``@kernel``s).
    return_count:
        When ``True``, return ``(indices, count)``; otherwise return ``indices``.
    """
    import numpy as np

    m_arr = _prepare_mask(mask)
    n_items = int(m_arr.shape[0])
    if n_items == 0:
        empty = np.empty((0,), dtype=np.int32)
        return (empty, 0) if return_count else empty

    flags = np.empty((n_items,), dtype=np.int32)
    offsets = np.empty((n_items + 1,), dtype=np.int32)
    dst_idx = np.empty((n_items,), dtype=np.int32)

    if target == "native":
        knls = _sort_csr_kernels()
        knls["mask_to_flags"](m_arr, flags)
        knls["exclusive_scan_plus_one"](flags, offsets)
        count = int(offsets[n_items])
        if count == 0:
            empty = np.empty((0,), dtype=np.int32)
            return (empty, 0) if return_count else empty
        knls["compact_dst_indices"](m_arr, offsets, dst_idx)
        out = np.empty((count,), dtype=np.int32)
        knls["compact_scatter_indices"](m_arr, dst_idx, out)
        return (out, count) if return_count else out

    if target != "c":
        raise ValueError(
            f"compact_indices supports target='c' or 'native', got {target!r}"
        )

    compiled = _compiled_compact_bundle(None)
    compiled["mask_to_flags"](mask=m_arr, flags=flags)
    compiled["exclusive_scan_plus_one"](counts=flags, row_ptr=offsets)
    count = int(offsets[n_items])
    if count == 0:
        empty = np.empty((0,), dtype=np.int32)
        return (empty, 0) if return_count else empty
    compiled["compact_dst_indices"](mask=m_arr, offsets=offsets, dst_idx=dst_idx)
    out = np.empty((count,), dtype=np.int32)
    compiled["compact_scatter_indices"](mask=m_arr, dst_idx=dst_idx, out_indices=out)
    return (out, count) if return_count else out


def compact(
    values: Any,
    mask: Any,
    *,
    target: str = "c",
    return_count: bool = False,
) -> Any:
    """Stream-compact 1D ``values`` keeping entries where ``mask[i] != 0``."""
    import numpy as np

    v_arr = np.ascontiguousarray(values)
    m_arr = _prepare_mask(mask)
    if v_arr.ndim != 1:
        raise ValueError(f"values must be 1D, got shape {v_arr.shape}")
    if v_arr.shape[0] != m_arr.shape[0]:
        raise ValueError(
            f"values length {v_arr.shape[0]} != mask length {m_arr.shape[0]}"
        )
    n_items = int(v_arr.shape[0])
    if n_items == 0:
        empty = np.empty((0,), dtype=v_arr.dtype)
        return (empty, 0) if return_count else empty

    flags = np.empty((n_items,), dtype=np.int32)
    offsets = np.empty((n_items + 1,), dtype=np.int32)
    dst_idx = np.empty((n_items,), dtype=np.int32)

    if target == "native":
        knls = _sort_csr_kernels()
        knls["mask_to_flags"](m_arr, flags)
        knls["exclusive_scan_plus_one"](flags, offsets)
        count = int(offsets[n_items])
        if count == 0:
            empty = np.empty((0,), dtype=v_arr.dtype)
            return (empty, 0) if return_count else empty
        knls["compact_dst_indices"](m_arr, offsets, dst_idx)
        out = np.empty((count,), dtype=v_arr.dtype)
        knls["compact_scatter_values"][v_arr.dtype.type](v_arr, m_arr, dst_idx, out)
        return (out, count) if return_count else out

    if target != "c":
        raise ValueError(f"compact supports target='c' or 'native', got {target!r}")

    compiled = _compiled_compact_bundle(v_arr.dtype.name)
    compiled["mask_to_flags"](mask=m_arr, flags=flags)
    compiled["exclusive_scan_plus_one"](counts=flags, row_ptr=offsets)
    count = int(offsets[n_items])
    if count == 0:
        empty = np.empty((0,), dtype=v_arr.dtype)
        return (empty, 0) if return_count else empty
    compiled["compact_dst_indices"](mask=m_arr, offsets=offsets, dst_idx=dst_idx)
    out = np.empty((count,), dtype=v_arr.dtype)
    compiled["compact_scatter_values"](
        values=v_arr, mask=m_arr, dst_idx=dst_idx, out_values=out
    )
    return (out, count) if return_count else out


def csr_bin(
    keys: Any,
    n_bins: int,
    *,
    target: str = "c",
) -> tuple[Any, Any]:
    """Bin items with keys in ``[0, n_bins)`` into CSR ``(row_ptr, col_idx)``.

    Parameters
    ----------
    keys:
        1D integer array of length ``N`` with values in ``[0, n_bins)``.
    n_bins:
        Non-negative number of bins.
    target:
        ``"c"`` (compiled ``StageBundle``, default) or ``"native"``.

    Returns
    -------
    row_ptr:
        ``int32`` array of shape ``(n_bins + 1,)`` with ``row_ptr[0] == 0``
        and ``row_ptr[n_bins] == N``.
    col_idx:
        ``int32`` array of shape ``(N,)`` holding the stable permutation of
        item indices grouped by bin.
    """
    import numpy as np

    if isinstance(n_bins, bool) or not isinstance(n_bins, int) or n_bins < 0:
        raise ValueError(f"n_bins must be a non-negative integer, got {n_bins!r}")
    k_raw = np.asarray(keys)
    if k_raw.ndim != 1:
        raise ValueError(f"keys must be 1D, got shape {k_raw.shape}")
    if k_raw.dtype.kind not in ("i", "u"):
        raise TypeError(f"keys must have integer dtype, got {k_raw.dtype}")

    n_items = int(k_raw.shape[0])
    if n_items == 0:
        return (
            np.zeros((n_bins + 1,), dtype=np.int32),
            np.empty((0,), dtype=np.int32),
        )
    if n_bins == 0:
        raise ValueError(f"cannot bin {n_items} items into 0 bins")

    k_min = int(k_raw.min())
    k_max = int(k_raw.max())
    if k_min < 0 or k_max >= n_bins:
        raise ValueError(
            f"csr_bin keys must lie in [0, {n_bins}), got range [{k_min}, {k_max}]"
        )
    k_arr = np.ascontiguousarray(k_raw, dtype=np.int32)

    counts = np.empty((n_bins,), dtype=np.int32)
    row_ptr = np.empty((n_bins + 1,), dtype=np.int32)
    dst_pos = np.empty((n_items,), dtype=np.int32)
    col_idx = np.empty((n_items,), dtype=np.int32)

    if target == "native":
        knls = _sort_csr_kernels()
        knls["csr_bin_counts"](k_arr, counts)
        knls["exclusive_scan_plus_one"](counts, row_ptr)
        knls["csr_bin_positions"](k_arr, row_ptr, dst_pos)
        knls["scatter_indices_by_pos"](dst_pos, col_idx)
        return row_ptr, col_idx

    if target != "c":
        raise ValueError(f"csr_bin supports target='c' or 'native', got {target!r}")

    compiled = _compiled_csr_bin_bundle()
    compiled["csr_bin_counts"](keys=k_arr, counts=counts)
    compiled["exclusive_scan_plus_one"](counts=counts, row_ptr=row_ptr)
    compiled["csr_bin_positions"](keys=k_arr, row_ptr=row_ptr, dst_pos=dst_pos)
    compiled["scatter_indices_by_pos"](dst_pos=dst_pos, col_idx=col_idx)
    return row_ptr, col_idx


def radix_sort_pairs(
    keys: Any,
    values: Any = None,
    *,
    target: str = "c",
) -> tuple[Any, Any]:
    """Stable parallel LSD radix sort of ``(keys, values)`` pairs.

    Supports ``uint32``, ``uint64``, ``int32``, and ``int64`` keys paired with
    ``int32`` or ``int64`` payloads. When ``values`` is ``None``, sorts
    ``np.arange(len(keys), dtype=np.int32)`` as the payload (stable argsort).
    """
    import numpy as np

    k_arr = np.ascontiguousarray(keys)
    if k_arr.ndim != 1:
        raise ValueError(f"keys must be 1D, got shape {k_arr.shape}")
    k_name = k_arr.dtype.name
    if k_name not in SUPPORTED_KEY_DTYPE_NAMES:
        raise TypeError(
            f"radix_sort_pairs supports key dtypes "
            f"{sorted(SUPPORTED_KEY_DTYPE_NAMES)}, got {k_name}"
        )

    n_items = int(k_arr.shape[0])
    if values is None:
        v_arr = np.arange(n_items, dtype=np.int32)
    else:
        v_arr = np.ascontiguousarray(values)
        if v_arr.ndim != 1:
            raise ValueError(f"values must be 1D, got shape {v_arr.shape}")
        if v_arr.shape[0] != n_items:
            raise ValueError(
                f"values length {v_arr.shape[0]} does not match keys length {n_items}"
            )
    v_name = v_arr.dtype.name
    if v_name not in SUPPORTED_PAYLOAD_DTYPE_NAMES:
        raise TypeError(
            f"radix_sort_pairs supports payload dtypes "
            f"{sorted(SUPPORTED_PAYLOAD_DTYPE_NAMES)}, got {v_name}"
        )

    if n_items <= 1:
        return k_arr.copy(), v_arr.copy()

    k_type = k_arr.dtype.type
    v_type = v_arr.dtype.type
    n_bytes = int(k_arr.dtype.itemsize)
    is_signed = k_arr.dtype.kind == "i"
    mask_ff = k_type(255)
    n_blocks = (n_items + RADIX_BLOCK_SIZE - 1) // RADIX_BLOCK_SIZE

    ka = k_arr.copy()
    va = v_arr.copy()
    kb = np.empty_like(ka)
    vb = np.empty_like(va)
    digits = np.empty((n_items,), dtype=np.int32)
    hist = np.empty((n_blocks, 256), dtype=np.int32)
    offsets = np.empty((n_blocks, 256), dtype=np.int32)
    dst_pos = np.empty((n_items,), dtype=np.int32)

    if target == "native":
        knls = _sort_csr_kernels()
        k_ext = knls["extract_radix_digits"][k_type]
        k_hist = knls["radix_block_histogram"]
        k_scan = knls["radix_scan_histograms"]
        k_pos = knls["radix_block_positions"]
        k_scat = knls["scatter_pairs"][k_type, v_type]
        for byte_idx in range(n_bytes):
            shift = k_type(byte_idx * 8)
            xor_mask = (
                k_type(128)
                if (is_signed and byte_idx == n_bytes - 1)
                else k_type(0)
            )
            k_ext(ka, shift, mask_ff, xor_mask, digits)
            k_hist(digits, hist)
            k_scan(hist, offsets)
            k_pos(digits, offsets, dst_pos)
            k_scat(ka, va, dst_pos, kb, vb)
            ka, va, kb, vb = kb, vb, ka, va
        return ka, va

    if target != "c":
        raise ValueError(
            f"radix_sort_pairs supports target='c' or 'native', got {target!r}"
        )

    compiled = _compiled_radix_bundle(k_name, v_name)
    fn_ext = compiled["extract_radix_digits"]
    fn_hist = compiled["radix_block_histogram"]
    fn_scan = compiled["radix_scan_histograms"]
    fn_pos = compiled["radix_block_positions"]
    fn_scat = compiled["scatter_pairs"]
    for byte_idx in range(n_bytes):
        shift = k_type(byte_idx * 8)
        xor_mask = k_type(128) if (is_signed and byte_idx == n_bytes - 1) else k_type(0)
        fn_ext(keys=ka, shift=shift, mask_ff=mask_ff, xor_mask=xor_mask, digits=digits)
        fn_hist(digits=digits, hist=hist)
        fn_scan(hist=hist, offsets=offsets)
        fn_pos(digits=digits, offsets=offsets, dst_pos=dst_pos)
        fn_scat(keys_in=ka, vals_in=va, dst_pos=dst_pos, keys_out=kb, vals_out=vb)
        ka, va, kb, vb = kb, vb, ka, va
    return ka, va


_COST_PARTITION_EXPORTS: frozenset[str] = frozenset(
    {
        "CostBalancedResult",
        "CostChunk",
        "CostPartition",
        "partition_by_cost",
        "run_cost_balanced",
    }
)


def __getattr__(name: str) -> Any:
    if name in _KERNEL_NAMES:
        return _sort_csr_kernels()[name]
    if name in _COST_PARTITION_EXPORTS:
        from loopty.pipeline import cost_partition

        return getattr(cost_partition, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
