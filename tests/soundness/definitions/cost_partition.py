"""Independent soundness definitions for ``loopty.pipeline.cost_partition`` kernels."""

from __future__ import annotations

import numpy as np

from loopty.pipeline import cost_partition
from soundness.library import close, defines, run


@defines(
    "cost_partition.cost_prefix_sum",
    "cost_partition.cost_search_boundaries",
    "cost_partition.cost_greedy_boundaries",
)
def cost_partition_kernels() -> None:
    for raw in ([], [0.0], [5.0], [1.0, 2.5, 0.0, 10.0, 0.5, 3.0]):
        costs = np.array(raw, dtype=np.float64)
        n = len(costs)
        got_prefix = run(
            cost_partition.cost_prefix_sum,
            costs=costs,
            prefix=np.zeros(n + 1, dtype=np.float64),
        )["prefix"]
        want_prefix = np.zeros(n + 1, dtype=np.float64)
        if n > 0:
            np.cumsum(costs, out=want_prefix[1:])
        close(got_prefix, want_prefix, 1e-12)

        if n > 0:
            total = float(want_prefix[n])
            targets = np.array(
                [total * 0.25, total * 0.5, total * 0.75], dtype=np.float64
            )
            got_bounds = run(
                cost_partition.cost_search_boundaries,
                interpreted=False,
                prefix=want_prefix,
                targets=targets,
                bounds=np.zeros(len(targets), dtype=np.int64),
            )["bounds"]
            # Independent reference: nearest prefix index per target
            want_bounds = np.empty(len(targets), dtype=np.int64)
            for k, tgt in enumerate(targets):
                lo = int(np.searchsorted(want_prefix, tgt, side="left"))
                lo = min(lo, n)
                if lo > 0 and (want_prefix[lo] - tgt) > (tgt - want_prefix[lo - 1]):
                    lo -= 1
                want_bounds[k] = lo
            close(got_bounds, want_bounds, 0.0)

            max_cost = np.float64(max(1.0, total / 3.0))
            got_greedy = run(
                cost_partition.cost_greedy_boundaries,
                interpreted=False,
                prefix=want_prefix,
                max_cost=max_cost,
                cuts=np.zeros(n + 1, dtype=np.int64),
                n_out=np.zeros(1, dtype=np.int64),
            )
            n_cuts = int(got_greedy["n_out"][0])
            cuts = got_greedy["cuts"][: n_cuts + 1]
            assert int(cuts[0]) == 0
            assert int(cuts[-1]) == n
            assert np.all(np.diff(cuts) >= 1)
            for j in range(n_cuts):
                s, e = int(cuts[j]), int(cuts[j + 1])
                if e - s > 1:
                    seg_cost = float(want_prefix[e] - want_prefix[s])
                    assert seg_cost <= float(max_cost) + 1e-12
