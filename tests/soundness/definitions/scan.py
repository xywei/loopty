"""Prefix-scan kernels: each block receives the sum of preceding blocks."""

from __future__ import annotations

import numpy as np

from loopty.stdlib.scan import make_exclusive_scan
from soundness.library import close, defines, run, sizes


@defines("scan.add_offsets_knl")
def add_offsets() -> None:
    block_size = 4
    plan = make_exclusive_scan(np.int64, block_size=block_size)
    for n, rng in sizes(7, 17):
        n_blocks = max(1, (n + block_size - 1) // block_size)
        base = rng.integers(-50, 50, size=n, dtype=np.int64)
        offsets = rng.integers(-100, 100, size=n_blocks, dtype=np.int64)
        got = run(
            plan.add_offsets_kernel,
            out=base.copy(),
            block_offsets=offsets,
        )["out"]
        want = np.array(
            [base[g] + offsets[g // block_size] for g in range(n)],
            dtype=np.int64,
        )
        close(got, want)
