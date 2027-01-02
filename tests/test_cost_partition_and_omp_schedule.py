"""Tests for checked OpenMP runtime schedules and cost-balanced partitioning.

Covers:
1. ``Schedule.parallel(..., schedule=..., chunk_size=...)`` / ``parallelize`` /
   ``LIRSchedule.parallelize_disjoint`` / ``schedule_dynamic`` across ``loopy``
   C99, ``compile_c(backend="lir")``, ``LIRTarget``, and non-polyhedral LIR.
2. Differential parity via ``check_backends_agree`` and ISL / LIR soundness
   refusal on loop-carried dependences and data races (``0 REFUTED``).
3. ``loopty.pipeline.cost_partition`` (and ``loopty.stdlib.sort_csr`` re-exports):
   compiled Loopty prefix-sum + binary-search partitioning, edge cases
   (``N=0``, ``N=1``, all-zeros, heavy outliers, skewed power-law ``1..4096``),
   greedy ``max_cost_per_chunk``, ledger ``Fact`` verification, and
   ``run_cost_balanced`` multi-threaded execution.
4. Real 4-thread OpenMP benchmark on skewed CSR SpMV comparing static, dynamic,
   guided, and cost-balanced chunk scheduling.
"""

from __future__ import annotations

import statistics
import subprocess
import sys
import time

import numpy as np
import pytest
from lanky.ledger import Status

from loopty import Arr, Fin, Real, Schedule, decided_facts, dims, emit_code, kernel
from loopty.backends.lir_target import lower_loopy_to_lir
from loopty.ir.lir import emit_c
from loopty.ir.lir_schedule import LIRSchedule, LIRTransformError
from loopty.pipeline import (
    CostBalancedResult,
    CostChunk,
    CostPartition,
    partition_by_cost,
    run_cost_balanced,
)
from loopty.pipeline import cost_partition as cp
from loopty.runtime import set_num_threads
from loopty.schedule import IllegalCast
from loopty.stdlib import sort_csr
from loopty.testing import check_backends_agree

# ---------------------------------------------------------------------------
# 1. Verified OpenMP Runtime Schedules (Schedule.parallel / LIRSchedule)
# ---------------------------------------------------------------------------


def test_polyhedral_parallel_openmp_schedule_codegen_and_parity() -> None:
    """Schedule.parallel(schedule=..., chunk_size=...) lowers cleanly everywhere."""
    (n,) = dims("n")

    @kernel
    def affine_axpy(
        a: Real,
        x: Arr[Fin[n], Real],
        y: Arr[Fin[n], Real],
        out: Arr[Fin[n], Real],
    ):
        for i in out.dom:
            out[i] = a * x[i] + y[i]

    facts = decided_facts(affine_axpy.term)
    assert not [f for f in facts if f.status is Status.REFUTED]

    cases = [
        (None, None, "#pragma omp parallel for"),
        ("static", None, "#pragma omp parallel for schedule(static)"),
        ("static", 8, "#pragma omp parallel for schedule(static, 8)"),
        (None, 12, "#pragma omp parallel for schedule(static, 12)"),
        ("dynamic", None, "#pragma omp parallel for schedule(dynamic)"),
        ("dynamic", 4, "#pragma omp parallel for schedule(dynamic, 4)"),
        ("guided", None, "#pragma omp parallel for schedule(guided)"),
        ("guided", 16, "#pragma omp parallel for schedule(guided, 16)"),
    ]

    for policy, chunk, expected in cases:
        s_par = Schedule(affine_axpy, target="c").parallel(
            affine_axpy.i, schedule=policy, chunk_size=chunk
        )
        s_alias = Schedule(affine_axpy, target="c").parallelize(
            affine_axpy.i, schedule=policy, chunk_size=chunk
        )
        c_src = emit_code(s_par)
        assert expected in c_src
        assert emit_code(s_alias) == c_src

        # LIRTarget lowering preserves schedule_policy & schedule_chunk
        lir_from_loopy = emit_c(lower_loopy_to_lir(s_par))
        if policy is not None or chunk is not None:
            assert expected in lir_from_loopy

        # compile_c(backend="lir") (including optimize_lir) preserves clause
        fn_lir = s_par.compile_c(backend="lir")
        if policy is not None or chunk is not None:
            assert expected in fn_lir.c_source

        # compile("c") + edge cases N=0, N=1, N=137 with NaN-filled output
        fn_loopy = s_par.compile("c")
        for size in (0, 1, 137):
            x = np.linspace(-3.0, 4.0, size, dtype=np.float64)
            y = np.linspace(1.5, -2.5, size, dtype=np.float64)
            want = 2.25 * x + y
            for fn in (fn_loopy, fn_lir):
                out = np.full(size, np.nan, dtype=np.float64)
                fn(2.25, x, y, out)
                np.testing.assert_allclose(out, want, rtol=1e-13, atol=1e-13)


def test_differential_backends_agree_across_omp_schedules() -> None:
    """check_backends_agree passes across static/dynamic/guided schedules."""
    (n,) = dims("n")

    @kernel
    def scale_shift(x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]):
        for i in out.dom:
            out[i] = 3.5 * x[i] - 0.75

    for policy, chunk in (("static", None), ("dynamic", 4), ("guided", 8)):
        sched = Schedule(scale_shift, target="c").parallel(
            scale_shift.i, schedule=policy, chunk_size=chunk
        )
        for size in (0, 1, 65):
            report = check_backends_agree(
                sched,
                {
                    "x": np.linspace(-5.0, 5.0, size, dtype=np.float64),
                    "out": np.zeros(size, dtype=np.float64),
                },
                backends=("python", "loopy", "lir", "optimize_lir"),
                rtol=1e-13,
                atol=1e-13,
            )
            assert set(report.backends_checked) == {
                "python",
                "loopy",
                "lir",
                "optimize_lir",
            }


def test_omp_schedule_preserves_isl_and_lir_soundness_refusals() -> None:
    """Dynamic/guided OpenMP schedules never bypass ISL or LIR dependence checks."""
    (n,) = dims("n")

    @kernel
    def carried_recurrence(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
        y[0] = x[0]
        for i in Fin[n - 1]:
            y[i + 1] = y[i] + x[i + 1]

    for policy in ("static", "dynamic", "guided"):
        with pytest.raises(IllegalCast):
            Schedule(carried_recurrence, target="c").parallel(
                carried_recurrence.i, schedule=policy, chunk_size=4
            )

    # Validation errors on Schedule.parallel
    @kernel
    def simple(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
        for i in y.dom:
            y[i] = x[i]

    base = Schedule(simple, target="c")
    with pytest.raises(ValueError, match="schedule must be one of"):
        base.parallel(simple.i, schedule="invalid")
    with pytest.raises(ValueError, match="chunk_size must be >= 1"):
        base.parallel(simple.i, schedule="dynamic", chunk_size=0)
    with pytest.raises(TypeError, match="chunk_size"):
        base.parallel(simple.i, schedule="guided", chunk_size=True)

    # Non-polyhedral LIRSchedule.parallelize_disjoint & Schedule.parallel
    m = dims("m")[0]

    @kernel(non_polyhedral=True)
    def indirect_race(
        idx: Arr[Fin[n], np.int64],
        x: Arr[Fin[n], np.float64],
        y: Arr[Fin[m], np.float64],
    ):
        for i in range(n):
            y[idx[i]] = x[i]

    with pytest.raises(LIRTransformError):
        LIRSchedule(indirect_race.to_lir().kernel).parallelize_disjoint(
            "i", schedule="guided", chunk_size=4
        )
    with pytest.raises(LIRTransformError):
        Schedule(indirect_race, target="c").parallel(
            "i", schedule="dynamic", chunk_size=4
        )


def test_non_polyhedral_schedule_parallel_and_lir_schedule_dynamic() -> None:
    """Non-polyhedral CSR SpMV lowers cleanly with Schedule.parallel & LIRSchedule."""
    n_rows, nnz, n_cols = dims("n_rows nnz n_cols")

    @kernel(non_polyhedral=True)
    def csr_spmv(
        row_ptr: Arr[Fin[n_rows + 1], np.int64],
        col_idx: Arr[Fin[nnz], np.int64],
        vals: Arr[Fin[nnz], np.float64],
        x: Arr[Fin[n_cols], np.float64],
        y: Arr[Fin[n_rows], np.float64],
    ):
        for r in range(n_rows):
            acc = 0.0
            for p in range(row_ptr[r], row_ptr[r + 1]):
                acc = acc + vals[p] * x[col_idx[p]]
            y[r] = acc

    s_guided = Schedule(csr_spmv, target="c").parallel(
        "r", schedule="guided", chunk_size=8
    )
    fn_guided = s_guided.compile_c()
    assert "#pragma omp parallel for schedule(guided, 8)" in fn_guided.c_source

    s_dyn = Schedule(csr_spmv, target="c").schedule_dynamic(
        "r", policy="dynamic", chunk_size=4
    )
    fn_dyn = s_dyn.compile_c()
    assert "#pragma omp parallel for schedule(dynamic, 4)" in fn_dyn.c_source

    with pytest.raises(LIRTransformError, match="either chunk=... or chunk_size="):
        Schedule(csr_spmv, target="c").schedule_dynamic(
            "r", policy="dynamic", chunk=2, chunk_size=4
        )

    # Verify numerical parity including empty rows
    row_ptr = np.array([0, 3, 3, 5, 6], dtype=np.int64)
    col_idx = np.array([0, 2, 4, 1, 3, 2], dtype=np.int64)
    vals = np.array([1.5, -2.0, 0.5, 4.0, -1.0, 3.25], dtype=np.float64)
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
    want = np.array(
        [
            sum(vals[p] * x[col_idx[p]] for p in range(row_ptr[r], row_ptr[r + 1]))
            for r in range(4)
        ],
        dtype=np.float64,
    )
    for fn in (fn_guided, fn_dyn):
        y = np.full(4, np.nan, dtype=np.float64)
        fn(row_ptr, col_idx, vals, x, y)
        np.testing.assert_allclose(y, want, rtol=1e-13, atol=1e-13)


# ---------------------------------------------------------------------------
# 2. Cost-Balanced Partitioning (loopty.pipeline.cost_partition & sort_csr)
# ---------------------------------------------------------------------------


def test_cost_partition_lazy_import_hygiene() -> None:
    """Importing loopty.pipeline.cost_partition loads zero heavy dependencies."""
    probe = (
        "import sys\n"
        "import loopty.pipeline.cost_partition as cp\n"
        "for mod in ('numpy', 'loopy', 'islpy', 'lanky'):\n"
        "    assert mod not in sys.modules, f'eager import: {mod}'\n"
        "assert hasattr(cp, 'partition_by_cost') and hasattr(cp, 'run_cost_balanced')\n"
    )
    subprocess.run([sys.executable, "-c", probe], check=True)


def test_cost_partition_reexports_and_isl_zero_refuted() -> None:
    """Re-exports from loopty.pipeline and loopty.stdlib.sort_csr match; 0 REFUTED."""
    assert sort_csr.partition_by_cost is partition_by_cost
    assert sort_csr.run_cost_balanced is run_cost_balanced
    assert sort_csr.CostChunk is CostChunk
    assert sort_csr.CostPartition is CostPartition
    assert sort_csr.CostBalancedResult is CostBalancedResult

    for dt in (np.int64, np.float64):
        facts = decided_facts(cp.cost_prefix_sum[dt].term)
        refuted = [f for f in facts if f.status is Status.REFUTED]
        assert not refuted, f"refuted obligations for {dt}: {refuted}"


@pytest.mark.parametrize(
    ("costs", "n_chunks"),
    [
        ([], 4),
        ([0], 4),
        ([7], 1),
        ([7], 4),
        ([0, 0, 0, 0, 0], 3),
        ([10, 10, 10, 10], 4),
        ([1000, 1, 1, 1, 1], 4),
        ([1, 1, 1, 1, 1000], 4),
        ([1.5, 0.0, 2.5, 10.0, 0.25, 3.75, 4.0], 3),
    ],
)
def test_partition_by_cost_c_matches_native_and_covers_exact(
    costs: list[int | float], n_chunks: int
) -> None:
    """Compiled C99 and native Python cost partitioning agree on every edge case."""
    p_c = partition_by_cost(costs, n_chunks=n_chunks, target="c")
    p_n = partition_by_cost(costs, n_chunks=n_chunks, target="native")

    assert p_c.ranges == p_n.ranges
    assert p_c.costs == p_n.costs
    assert p_c.total_items == len(costs)
    assert p_c.fact is not None and p_c.fact.status is Status.DECIDED
    assert p_c.fact.provenance["disjoint"] is True
    assert p_c.fact.provenance["full_coverage"] is True

    # Verify offsets_array and to_bounds_arrays round-trip exactly
    offsets = p_c.offsets_array()
    starts, ends = p_c.to_bounds_arrays()
    assert len(offsets) == len(p_c) + 1
    assert len(starts) == len(p_c) and len(ends) == len(p_c)
    if len(costs) > 0:
        assert int(offsets[0]) == 0
        assert int(offsets[-1]) == len(costs)
        for idx, chunk in enumerate(p_c):
            assert int(starts[idx]) == chunk.start
            assert int(ends[idx]) == chunk.end
            assert int(offsets[idx]) == chunk.start
            assert int(offsets[idx + 1]) == chunk.end


def test_partition_by_cost_drop_empty_false_and_greedy_max_cost() -> None:
    """drop_empty=False keeps chunk count; max_cost_per_chunk isolates outliers."""
    p_keep = partition_by_cost([100, 1, 1, 1], n_chunks=4, drop_empty=False)
    assert len(p_keep) == 4
    assert p_keep[0].start == 0
    assert p_keep[-1].end == 4
    assert sum(c.size for c in p_keep) == 4

    costs = [1, 2, 100, 3, 4, 2, 50, 1, 1, 1]
    p_greedy_c = partition_by_cost(costs, max_cost_per_chunk=7, target="c")
    p_greedy_n = partition_by_cost(costs, max_cost_per_chunk=7, target="native")
    assert p_greedy_c.ranges == p_greedy_n.ranges
    assert p_greedy_c.costs == p_greedy_n.costs
    assert p_greedy_c.fact is not None and p_greedy_c.fact.status is Status.DECIDED
    for chunk in p_greedy_c:
        if chunk.size > 1:
            assert chunk.cost <= 7
        else:
            # Singleton chunks either fit <= 7 or isolate a heavy item > 7
            assert chunk.cost == costs[chunk.start]


def test_partition_by_cost_skewed_power_law_load_balance() -> None:
    """Heavily skewed power-law row lengths (1..4096) achieve near-1.0 imbalance."""
    rng = np.random.default_rng(2026)
    n_rows = 4096
    # Front-loaded heavy power-law distribution: first 10% have lengths up to 4096
    heavy = rng.integers(512, 4097, size=n_rows // 10, dtype=np.int64)
    light = rng.integers(1, 17, size=n_rows - len(heavy), dtype=np.int64)
    costs = np.concatenate([heavy, light])

    n_chunks = 8
    part = partition_by_cost(costs, n_chunks=n_chunks)
    assert part.total_items == n_rows
    assert part.total_cost == int(np.sum(costs))
    assert part.imbalance_ratio < 1.05, (
        f"expected near-1.0 balance, got {part.imbalance_ratio}"
    )

    # Compare against naive static index split
    static_edges = np.linspace(0, n_rows, n_chunks + 1, dtype=np.int64)
    static_costs = [
        int(np.sum(costs[static_edges[k] : static_edges[k + 1]]))
        for k in range(n_chunks)
    ]
    static_imbalance = max(static_costs) / (sum(static_costs) / n_chunks)
    assert static_imbalance > 4.0
    assert part.imbalance_ratio < static_imbalance / 3.0


def test_partition_by_cost_validation_errors() -> None:
    """Invalid inputs raise clear ValueError / TypeError."""
    with pytest.raises(ValueError, match="exactly one"):
        partition_by_cost([1, 2, 3])
    with pytest.raises(ValueError, match="exactly one"):
        partition_by_cost([1, 2, 3], n_chunks=2, max_cost_per_chunk=5)
    with pytest.raises(ValueError, match="non-negative"):
        partition_by_cost([1.0, -0.5, 2.0], n_chunks=2)
    with pytest.raises(ValueError, match="finite"):
        partition_by_cost([1.0, np.nan, 2.0], n_chunks=2)
    with pytest.raises(ValueError, match="finite"):
        partition_by_cost([1.0, np.inf, 2.0], n_chunks=2)
    with pytest.raises(ValueError, match="1D"):
        partition_by_cost(np.ones((2, 3)), n_chunks=2)
    with pytest.raises(ValueError, match="n_chunks"):
        partition_by_cost([1, 2, 3], n_chunks=0)
    with pytest.raises(ValueError, match="max_cost_per_chunk"):
        partition_by_cost([1, 2, 3], max_cost_per_chunk=0.0)


def test_run_cost_balanced_inline_and_multithreaded() -> None:
    """run_cost_balanced matches sequential reference on both 1 and 4 workers."""
    costs = np.array([100, 1, 1, 50, 2, 3, 80, 1, 1, 40, 1, 2], dtype=np.int64)
    data = np.arange(1, len(costs) + 1, dtype=np.float64)

    res_seq = run_cost_balanced(
        lambda s, e: float(np.sum(data[s:e] ** 2)),
        costs,
        n_chunks=4,
        workers=1,
    )
    res_par = run_cost_balanced(
        lambda s, e: float(np.sum(data[s:e] ** 2)),
        costs,
        n_chunks=4,
        workers=4,
    )
    assert res_seq.workers == 1
    assert res_par.workers == min(4, len(res_par.partition))
    assert res_seq.results == res_par.results
    np.testing.assert_allclose(sum(res_par.results), float(np.sum(data**2)))

    # pass_chunk=True + precomputed partition + empty input
    res_chunk = run_cost_balanced(
        lambda c: (c.chunk_id, c.start, c.end, c.cost),
        costs,
        partition=res_seq.partition,
        pass_chunk=True,
        workers=2,
    )
    assert len(res_chunk.results) == len(res_seq.partition)
    assert res_chunk.results[0][0] == 0

    res_empty = run_cost_balanced(lambda s, e: s + e, [], n_chunks=4, workers=4)
    assert res_empty.results == ()
    assert res_empty.partition.total_items == 0


# ---------------------------------------------------------------------------
# 3. Real 4-Thread Speedup Benchmark: Skewed CSR SpMV (Static vs Guided/Cost)
# ---------------------------------------------------------------------------


def test_skewed_csr_spmv_4t_guided_and_cost_balanced_speedup() -> None:
    """Measure real 4T speedup of guided/dynamic/cost-balanced vs static CSR SpMV."""
    n_rows = 4096
    n_cols = 4096
    # Severely front-loaded power-law row lengths (1..4096):
    # First 512 rows have length 2048..4096 (~85% of nnz), remaining 3584 have 1..16.
    # Under static OpenMP with 4 threads, thread 0 gets rows [0..1024) (all heavy!),
    # while threads 1..3 finish almost immediately and sit idle.
    rng = np.random.default_rng(7)
    heavy_lens = rng.integers(2048, 4097, size=512, dtype=np.int64)
    light_lens = rng.integers(1, 17, size=n_rows - 512, dtype=np.int64)
    row_lens = np.concatenate([heavy_lens, light_lens])

    row_ptr = np.zeros(n_rows + 1, dtype=np.int64)
    np.cumsum(row_lens, out=row_ptr[1:])
    nnz_val = int(row_ptr[-1])
    col_idx = rng.integers(0, n_cols, size=nnz_val, dtype=np.int64)
    vals = rng.standard_normal(nnz_val, dtype=np.float64)
    x = rng.standard_normal(n_cols, dtype=np.float64)

    # Independent NumPy reference via reduceat
    non_empty = np.flatnonzero(row_lens > 0)
    y_ref = np.zeros(n_rows, dtype=np.float64)
    y_ref[non_empty] = np.add.reduceat(vals * x[col_idx], row_ptr[non_empty])

    nr_d, nnz_d, nc_d, nch_d = dims("n_rows nnz n_cols n_chunks")

    @kernel(non_polyhedral=True)
    def csr_spmv_rows(
        rp: Arr[Fin[nr_d + 1], np.int64],
        ci: Arr[Fin[nnz_d], np.int64],
        vv: Arr[Fin[nnz_d], np.float64],
        xv: Arr[Fin[nc_d], np.float64],
        yv: Arr[Fin[nr_d], np.float64],
    ):
        for r in range(nr_d):
            acc = 0.0
            for p in range(rp[r], rp[r + 1]):
                acc = acc + vv[p] * xv[ci[p]]
            yv[r] = acc

    @kernel(non_polyhedral=True)
    def csr_spmv_chunked(
        chunk_offsets: Arr[Fin[nch_d + 1], np.int64],
        rp: Arr[Fin[nr_d + 1], np.int64],
        ci: Arr[Fin[nnz_d], np.int64],
        vv: Arr[Fin[nnz_d], np.float64],
        xv: Arr[Fin[nc_d], np.float64],
        yv: Arr[Fin[nr_d], np.float64],
    ):
        for ch in range(nch_d):
            for r in range(chunk_offsets[ch], chunk_offsets[ch + 1]):
                acc = 0.0
                for p in range(rp[r], rp[r + 1]):
                    acc = acc + vv[p] * xv[ci[p]]
                yv[r] = acc

    fn_static = (
        Schedule(csr_spmv_rows, target="c")
        .parallel("r", schedule="static")
        .compile_c()
    )
    fn_guided = (
        Schedule(csr_spmv_rows, target="c")
        .parallel("r", schedule="guided", chunk_size=8)
        .compile_c()
    )
    fn_dynamic = (
        Schedule(csr_spmv_rows, target="c")
        .parallel("r", schedule="dynamic", chunk_size=8)
        .compile_c()
    )

    part = partition_by_cost(row_lens, n_chunks=16)
    chunk_offsets = part.offsets_array()
    assert part.imbalance_ratio < 1.05

    fn_cost_balanced = (
        Schedule(csr_spmv_chunked, target="c")
        .parallelize_disjoint(
            "ch",
            schedule="static",
            waive_reason="cost_partition verified disjoint contiguous row ranges",
        )
        .compile_c()
    )

    assert "#pragma omp parallel for schedule(static)" in fn_static.c_source
    assert "#pragma omp parallel for schedule(guided, 8)" in fn_guided.c_source
    assert "#pragma omp parallel for schedule(dynamic, 8)" in fn_dynamic.c_source
    assert "#pragma omp parallel for schedule(static)" in fn_cost_balanced.c_source

    def _bench(call_fn, reps: int = 9) -> float:
        for _ in range(2):
            call_fn()
        times = []
        for _ in range(reps):
            t0 = time.perf_counter()
            call_fn()
            times.append((time.perf_counter() - t0) * 1000.0)
        return float(statistics.median(times))

    with set_num_threads(4):
        y_st = np.full(n_rows, np.nan, dtype=np.float64)
        y_gd = np.full(n_rows, np.nan, dtype=np.float64)
        y_dy = np.full(n_rows, np.nan, dtype=np.float64)
        y_cb = np.full(n_rows, np.nan, dtype=np.float64)

        fn_static(row_ptr, col_idx, vals, x, y_st)
        fn_guided(row_ptr, col_idx, vals, x, y_gd)
        fn_dynamic(row_ptr, col_idx, vals, x, y_dy)
        fn_cost_balanced(chunk_offsets, row_ptr, col_idx, vals, x, y_cb)

        for y_got in (y_st, y_gd, y_dy, y_cb):
            np.testing.assert_allclose(y_got, y_ref, rtol=1e-11, atol=1e-11)

        t_static = _bench(lambda: fn_static(row_ptr, col_idx, vals, x, y_st))
        t_guided = _bench(lambda: fn_guided(row_ptr, col_idx, vals, x, y_gd))
        t_dynamic = _bench(lambda: fn_dynamic(row_ptr, col_idx, vals, x, y_dy))
        t_cost_bal = _bench(
            lambda: fn_cost_balanced(chunk_offsets, row_ptr, col_idx, vals, x, y_cb)
        )

    assert t_static > 0.0 and t_guided > 0.0 and t_dynamic > 0.0 and t_cost_bal > 0.0
    # On 4+ cores with front-loaded skew, balanced scheduling beats static cleanly.
    best_balanced = min(t_guided, t_dynamic, t_cost_bal)
    assert best_balanced < t_static, (
        f"Expected guided ({t_guided:.3f} ms), dynamic ({t_dynamic:.3f} ms), or "
        f"cost_balanced ({t_cost_bal:.3f} ms) to beat static ({t_static:.3f} ms)"
    )
    assert "#pragma omp parallel for schedule(guided)" in (
        Schedule(csr_spmv_rows, target="c").parallel("r", schedule="guided").emit_c()
    )
