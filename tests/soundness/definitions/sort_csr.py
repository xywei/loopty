"""Independent soundness definitions for ``loopty.stdlib.sort_csr`` primitives."""

from __future__ import annotations

import numpy as np

from loopty.stdlib import sort_csr
from soundness.library import close, defines, run


@defines(
    "sort_csr.mask_to_flags",
    "sort_csr.exclusive_scan_plus_one",
    "sort_csr.compact_dst_indices",
    "sort_csr.compact_scatter_indices",
    "sort_csr.compact_scatter_values",
)
def sort_csr_compaction() -> None:
    for mask_list in ([], [0], [1], [0, -3, 1, 0, 5, 0, 2]):
        mask = np.array(mask_list, dtype=np.int32)
        n = len(mask)
        vals = np.arange(n, dtype=np.int32) * np.int32(3) - np.int32(7)

        got_flags = run(
            sort_csr.mask_to_flags,
            mask=mask,
            flags=np.zeros(n, dtype=np.int32),
        )["flags"]
        want_flags = (mask != 0).astype(np.int32)
        close(got_flags, want_flags, 0.0)

        got_off = run(
            sort_csr.exclusive_scan_plus_one,
            counts=got_flags,
            row_ptr=np.zeros(n + 1, dtype=np.int32),
        )["row_ptr"]
        want_off = np.zeros(n + 1, dtype=np.int32)
        if n > 0:
            np.cumsum(want_flags, out=want_off[1:])
        close(got_off, want_off, 0.0)

        got_dst = run(
            sort_csr.compact_dst_indices,
            mask=mask,
            offsets=got_off,
            dst_idx=np.zeros(n, dtype=np.int32),
        )["dst_idx"]
        count = int(got_off[n])
        if count > 0:
            got_idx = run(
                sort_csr.compact_scatter_indices,
                mask=mask,
                dst_idx=got_dst,
                out_indices=np.zeros(count, dtype=np.int32),
            )["out_indices"]
            close(got_idx, np.flatnonzero(mask).astype(np.int32), 0.0)

            got_vals = run(
                sort_csr.compact_scatter_values,
                values=vals,
                mask=mask,
                dst_idx=got_dst,
                out_values=np.zeros(count, dtype=np.int32),
            )["out_values"]
            close(got_vals, vals[mask != 0], 0.0)


@defines(
    "sort_csr.csr_bin_counts",
    "sort_csr.csr_bin_positions",
    "sort_csr.scatter_indices_by_pos",
)
def sort_csr_binning() -> None:
    for keys_list, n_bins in (([], 3), ([0], 1), ([3, 1, 3, 0, 1, 3, 2, 0], 5)):
        keys = np.array(keys_list, dtype=np.int32)
        n = len(keys)

        got_cnt = run(
            sort_csr.csr_bin_counts,
            keys=keys,
            counts=np.zeros(n_bins, dtype=np.int32),
        )["counts"]
        want_cnt = np.bincount(keys, minlength=n_bins).astype(np.int32)
        close(got_cnt, want_cnt, 0.0)

        row_ptr = np.zeros(n_bins + 1, dtype=np.int32)
        np.cumsum(want_cnt, out=row_ptr[1:])
        got_pos = run(
            sort_csr.csr_bin_positions,
            keys=keys,
            row_ptr=row_ptr,
            dst_pos=np.zeros(n, dtype=np.int32),
        )["dst_pos"]

        got_col = run(
            sort_csr.scatter_indices_by_pos,
            dst_pos=got_pos,
            col_idx=np.zeros(n, dtype=np.int32),
        )["col_idx"]
        want_col = np.argsort(keys, kind="stable").astype(np.int32)
        close(got_col, want_col, 0.0)


@defines(
    "sort_csr.extract_radix_digits",
    "sort_csr.radix_block_histogram",
    "sort_csr.radix_scan_histograms",
    "sort_csr.radix_block_positions",
    "sort_csr.scatter_pairs",
)
def sort_csr_radix_stages() -> None:
    keys = np.array([0x12345678, 0, 0xFFFFFFFF, 0x00000078, 42, 42], dtype=np.uint32)
    vals = np.arange(len(keys), dtype=np.int32)
    n = len(keys)

    got_dig = run(
        sort_csr.extract_radix_digits,
        keys=keys,
        shift=np.uint32(0),
        mask_ff=np.uint32(255),
        xor_mask=np.uint32(0),
        digits=np.zeros(n, dtype=np.int32),
    )["digits"]
    want_dig = (keys & np.uint32(255)).astype(np.int32)
    close(got_dig, want_dig, 0.0)

    got_hist = run(
        sort_csr.radix_block_histogram,
        interpreted=False,
        digits=got_dig,
        hist=np.zeros((1, 256), dtype=np.int32),
    )["hist"]
    want_hist = np.bincount(want_dig, minlength=256).astype(np.int32)[None, :]
    close(got_hist, want_hist, 0.0)

    got_off = run(
        sort_csr.radix_scan_histograms,
        interpreted=False,
        hist=got_hist,
        offsets=np.zeros((1, 256), dtype=np.int32),
    )["offsets"]
    want_off = np.zeros((1, 256), dtype=np.int32)
    want_off[0, 1:] = np.cumsum(want_hist[0, :-1])
    close(got_off, want_off, 0.0)

    got_pos = run(
        sort_csr.radix_block_positions,
        interpreted=False,
        digits=got_dig,
        offsets=got_off,
        dst_pos=np.zeros(n, dtype=np.int32),
    )["dst_pos"]

    got_scat = run(
        sort_csr.scatter_pairs,
        keys_in=keys,
        vals_in=vals,
        dst_pos=got_pos,
        keys_out=np.zeros_like(keys),
        vals_out=np.zeros_like(vals),
    )
    order = np.argsort(want_dig, kind="stable")
    close(got_scat["keys_out"], keys[order], 0.0)
    close(got_scat["vals_out"], vals[order], 0.0)
