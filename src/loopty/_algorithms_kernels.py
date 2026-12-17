"""Verified Loopty ``@kernel`` building blocks for :mod:`loopty.algorithms`.

Kept in a private submodule imported lazily on first OpenCL use so importing
:mod:`loopty`, :mod:`loopty.algorithms`, or :mod:`loopty.stdlib.algorithms`
never pulls in ``loopy``, ``islpy``, or ``pyopencl``.
"""

from __future__ import annotations

import numpy as np

from loopty import Arr, Const, DType, Fin, Schedule, kernel, scratch
from loopty.math import where

T = DType("T", default=np.int64)
TI = DType("TI", default=np.int32, kind="integer")

DEFAULT_SCAN_BLOCK_SIZE = 128


@kernel
def block_scan(
    inp: Arr[Fin[n_in], T],  # noqa: F821
    out: Arr[Fin[n_in], T],  # noqa: F821
    block_sums: Arr[Fin[n_blk], T],  # noqa: F821
    *,
    block_size: Const[int] = DEFAULT_SCAN_BLOCK_SIZE,
    exclusive: Const[bool] = True,
):
    for b in block_sums.dom:
        acc = scratch((1,), dtype=T)
        acc[0] = 0
        for k in Fin.loop(block_size):
            if b * block_size + k < inp.dom.size:
                if exclusive:
                    out[b * block_size + k] = acc[0]
                    acc[0] += inp[b * block_size + k]
                else:
                    acc[0] += inp[b * block_size + k]
                    out[b * block_size + k] = acc[0]
        block_sums[b] = acc[0]


@kernel
def block_add_offset(
    vals: Arr[Fin[n_in], T],  # noqa: F821
    block_offs: Arr[Fin[n_blk], T],  # noqa: F821
    out: Arr[Fin[n_in], T],  # noqa: F821
    *,
    block_size: Const[int] = DEFAULT_SCAN_BLOCK_SIZE,
):
    for b in block_offs.dom:
        for k in Fin.loop(block_size):
            if b * block_size + k < out.dom.size:
                out[b * block_size + k] = vals[b * block_size + k] + block_offs[b]


@kernel
def mask_to_int32(
    mask: Arr[Fin[n_in], T],  # noqa: F821
    flags: Arr[Fin[n_in], np.int32],  # noqa: F821
):
    for i in mask.dom:
        if mask[i] != 0:
            flags[i] = 1
        else:
            flags[i] = 0


@kernel
def gather_1d(
    vals: Arr[Fin[n_in], T],  # noqa: F821
    idx: Arr[Fin[n_out], Fin[n_in]],  # noqa: F821
    out: Arr[Fin[n_out], T],  # noqa: F821
):
    for j in out.dom:
        out[j] = vals[idx[j]]


@kernel
def gather_2d(
    vals: Arr[Fin[n_in], Fin[n_cols], T],  # noqa: F821
    idx: Arr[Fin[n_out], Fin[n_in]],  # noqa: F821
    out: Arr[Fin[n_out], Fin[n_cols], T],  # noqa: F821
):
    for j, c in out.dom:
        out[j, c] = vals[idx[j], c]


@kernel
def hist_counts(
    bin_ids: Arr[Fin[n_in], Fin[n_bins]],  # noqa: F821
    counts: Arr[Fin[n_bins], TI],  # noqa: F821
):
    for i in bin_ids.dom:
        counts[bin_ids[i]] += 1


@kernel
def mark_unique_bounds(
    arr: Arr[Fin[n_in], T],  # noqa: F821
    mask: Arr[Fin[n_in], np.int32],  # noqa: F821
):
    for i in arr.dom:
        if i == 0:
            mask[i] = 1
        else:
            mask[i] = where(arr[i] != arr[i - 1], np.int32(1), np.int32(0))


@kernel
def run_lengths(
    first: Arr[Fin[n_unique], TI],  # noqa: F821
    counts: Arr[Fin[n_unique], TI],  # noqa: F821
    n_total: TI,
):
    for j in counts.dom:
        if j + 1 < counts.dom.size:
            counts[j] = first[j + 1] - first[j]
        else:
            counts[j] = n_total - first[j]


@kernel
def iota(out: Arr[Fin[n_in], TI]):  # noqa: F821
    for i in out.dom:
        out[i] = i


def build_opencl_schedules() -> dict[str, Schedule]:
    """Build adaptive OpenCL schedules for all algorithm building-block kernels."""
    return {
        "block_scan": Schedule(block_scan, target="opencl").parallel_for(
            block_scan.b, device="auto"
        ),
        "block_add_offset": Schedule(block_add_offset, target="opencl").parallel_for(
            (block_add_offset.b, block_add_offset.k), device="auto"
        ),
        "mask_to_int32": Schedule(mask_to_int32, target="opencl").parallel_for(
            mask_to_int32.i, device="auto"
        ),
        "gather_1d": Schedule(gather_1d, target="opencl").parallel_for(
            gather_1d.j, device="auto"
        ),
        "gather_2d": Schedule(gather_2d, target="opencl").parallel_for(
            (gather_2d.j, gather_2d.c), device="auto"
        ),
        "hist_counts": Schedule(hist_counts, target="opencl")
        .atomic(hist_counts.counts)
        .parallel_for(hist_counts.i, device="auto"),
        "mark_unique_bounds": Schedule(
            mark_unique_bounds, target="opencl"
        ).parallel_for(mark_unique_bounds.i, device="auto"),
        "run_lengths": Schedule(run_lengths, target="opencl").parallel_for(
            run_lengths.j, device="auto"
        ),
        "iota": Schedule(iota, target="opencl").parallel_for(iota.i, device="auto"),
    }
