"""Self-hosting IslOracle Timsort-Tier Fast-Path Case Study.

Runs a reproducible A/B benchmark comparing:
  - Baseline (``LOOPTY_ISL_FASTPATHS=0``): Tier 4 exact ISL under ``isl_quota``
  - Timsort Tiers (``LOOPTY_ISL_FASTPATHS=1``): Guarded Tiers 0-3 + Tier 4 fallback

across four representative Loopty verification workloads:
  1. Matmul tiling & schedule verification (real Loopty ``Schedule`` + oracle queries)
  2. 3D FMM stencil / triangular interaction & contraction obligations
  3. FlashAttention 4D causal + sliding-window domain & schedule verification
  4. 6D separable multi-axis product domains & maps

Reports exact per-tier hit breakdown, zero-disagreement soundness audit, and
measured speedup for both cold-cache (pure algorithmic tiers) and warm-session
(schedule-exploration reuse) regimes.

Run with::

    uv run --no-sources python examples/isl_timsort_study.py
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import islpy as isl
from lanky.ledger import Status

from loopty import Arr, Fin, Real, Schedule, kernel
from loopty.oracle import (
    ENV_ISL_FASTPATHS,
    clear_oracle_fastpath_cache,
    is_bijection_on,
    is_bijective,
    is_empty,
    is_monotone,
    is_subset,
    oracle_fastpath_stats,
    reset_oracle_fastpath_stats,
)


@dataclass(frozen=True)
class WorkloadResult:
    name: str
    queries: int
    disagreements: int
    baseline_ms: float
    timsort_cold_ms: float
    timsort_warm_ms: float
    cold_stats: dict[str, Any]
    warm_stats: dict[str, Any]

    @property
    def cold_speedup(self) -> float:
        return (
            self.baseline_ms / self.timsort_cold_ms if self.timsort_cold_ms > 0 else 0.0
        )

    @property
    def warm_speedup(self) -> float:
        return (
            self.baseline_ms / self.timsort_warm_ms if self.timsort_warm_ms > 0 else 0.0
        )


# {{{ Workload 1: Real Loopty Matmul Tiling & Schedule Exploration


@kernel
def _gemm_kernel(
    A: Arr[Fin[m], Fin[k], Real],  # noqa: F821
    B: Arr[Fin[k], Fin[n], Real],  # noqa: F821
    C: Arr[Fin[m], Fin[n], Real],  # noqa: F821
) -> None:
    for i in C.dom[0]:
        for j in C.dom[1]:
            for t in A.dom[1]:
                C[i, j] += A[i, t] * B[t, j]


def _build_matmul_queries() -> Callable[[], list[bool]]:
    """Build real Loopty GEMM tile/split/interchange verification queries."""
    tile_configs = [(8, 8, 4), (16, 16, 8), (32, 32, 8), (64, 32, 16)]
    dom = isl.Set(
        "[m, n, k] -> { [i, j, t] : 0 <= i < m and 0 <= j < n and 0 <= t < k }"
    )
    arr_a = isl.Set(
        "[m, n, k] -> { [i, j, t] : "
        "0 <= i < m + 1 and 0 <= j < n + 1 and 0 <= t < k + 1 }"
    )
    dep_k = isl.Map(
        "[m, n, k] -> { [i, j, t] -> [i, j, t + 1] : "
        "0 <= i < m and 0 <= j < n and 0 <= t < k - 1 }"
    )
    maps_and_scheds: list[tuple[isl.Map, isl.Map]] = []
    for bm, bn, bk in tile_configs:
        tile_map = isl.Map(
            f"[m, n, k] -> {{ [i, j, t] -> [io, jo, to, ii, ji, ti] : "
            f"io = floord(i, {bm}) and ii = i - {bm}*io and "
            f"jo = floord(j, {bn}) and ji = j - {bn}*jo and "
            f"to = floord(t, {bk}) and ti = t - {bk}*to and "
            f"0 <= i < m and 0 <= j < n and 0 <= t < k }}"
        )
        step_map = isl.Map(
            f"{{ [i, j, t] -> [io, jo, to, ii, ji, ti] : "
            f"io = floord(i, {bm}) and ii = i - {bm}*io and "
            f"jo = floord(j, {bn}) and ji = j - {bn}*jo and "
            f"to = floord(t, {bk}) and ti = t - {bk}*to }}"
        )
        maps_and_scheds.append((tile_map, step_map))

    def run() -> list[bool]:
        verdicts: list[bool] = []
        verdicts.append(not is_empty(dom))
        verdicts.append(bool(is_subset(dom, arr_a)))
        for tile_map, step_map in maps_and_scheds:
            verdicts.append(bool(is_bijective(tile_map)))
            verdicts.append(bool(is_bijection_on(step_map, dom)))
            verdicts.append(bool(is_monotone(tile_map, dep_k)))
        return verdicts

    return run


# }}}


# {{{ Workload 2: 3D FMM Stencil / Triangular Interaction & Contraction


@kernel
def _stencil_3d_kernel(
    u: Arr[Fin[nx], Fin[ny], Fin[nz], Real],  # noqa: F821
    out: Arr[Fin[nx], Fin[ny], Fin[nz], Real],  # noqa: F821
) -> None:
    for ix, iy, iz in out.dom:
        if (
            (ix > 0)
            & (ix + 1 < out.dom[0].size)
            & (iy > 0)
            & (iy + 1 < out.dom[1].size)
            & (iz > 0)
            & (iz + 1 < out.dom[2].size)
        ):
            out[ix, iy, iz] = (
                u[ix - 1, iy, iz]
                + u[ix + 1, iy, iz]
                + u[ix, iy - 1, iz]
                + u[ix, iy + 1, iz]
                + u[ix, iy, iz - 1]
                + u[ix, iy, iz + 1]
            )


def _build_fmm_queries() -> Callable[[], list[bool]]:
    """3D FMM box/halo bounds, triangular pairwise interactions, and stencil deps."""
    interior = isl.Set(
        "[nx, ny, nz] -> { [x, y, z] : "
        "1 <= x < nx - 1 and 1 <= y < ny - 1 and 1 <= z < nz - 1 }"
    )
    grid = isl.Set(
        "[nx, ny, nz] -> { [x, y, z] : 0 <= x < nx and 0 <= y < ny and 0 <= z < nz }"
    )
    halo_xp = isl.Set(
        "[nx, ny, nz] -> { [x, y, z] : "
        "2 <= x < nx and 1 <= y < ny - 1 and 1 <= z < nz - 1 }"
    )
    # Symmetric FMM P2P interaction triangle: 0 <= src < tgt < nboxes
    tri_strict = isl.Set(
        "[nboxes] -> { [tgt, src] : 0 <= tgt < nboxes and 0 <= src < tgt }"
    )
    tri_diag = isl.Set(
        "[nboxes] -> { [tgt, src] : 0 <= tgt < nboxes and 0 <= src <= tgt }"
    )
    full_pairs = isl.Set(
        "[nboxes] -> { [tgt, src] : 0 <= tgt < nboxes and 0 <= src < nboxes }"
    )
    # 3D near-field banded interaction: |dx|, |dy| <= 1, strict z-sweep
    near_band = isl.Set(
        "[nx, ny, nz] -> { [x, y, z] : "
        "0 <= x < nx and 0 <= y < ny and 0 <= z < nz and "
        "x - 2 <= y <= x + 2 and y - 2 <= z <= y + 2 }"
    )
    sched_fmm = isl.Map(
        "[nx, ny, nz] -> { [s = 1, x, y, z] -> [1, x, y, z, 0] : "
        "0 <= x < nx and 0 <= y < ny and 0 <= z < nz; "
        "[s = 2, x, y, z] -> [1, x + 1, y, z, 1] : "
        "0 <= x < nx and 0 <= y < ny and 0 <= z < nz }"
    )
    dep_fmm = isl.Map(
        "[nx, ny, nz] -> { "
        "[s = 1, x, y, z] -> [s' = 2, x' = x, y' = y, z' = z] : "
        "0 <= x < nx and 0 <= y < ny and 0 <= z < nz; "
        "[s = 1, x, y, z] -> [s' = 2, x' = x - 1, y' = y, z' = z] : "
        "1 <= x < nx and 0 <= y < ny and 0 <= z < nz }"
    )
    # Inequality sweep dependence along target axis
    sched_tri = isl.Map(
        "[nboxes] -> { [tgt, src] -> [tgt, src] : "
        "0 <= tgt < nboxes and 0 <= src <= tgt }"
    )
    dep_tri = isl.Map(
        "[nboxes] -> { [tgt, src] -> [tgt', src'] : "
        "0 <= tgt < tgt' < nboxes and 0 <= src <= tgt and src' = src }"
    )

    def run() -> list[bool]:
        return [
            not is_empty(interior),
            bool(is_subset(interior, grid)),
            bool(is_subset(halo_xp, grid)),
            not is_empty(tri_strict),
            bool(is_subset(tri_strict, tri_diag)),
            bool(is_subset(tri_diag, full_pairs)),
            bool(is_subset(near_band, grid)),
            bool(is_monotone(sched_fmm, dep_fmm)),
            bool(is_monotone(sched_tri, dep_tri)),
        ]

    return run


# }}}


# {{{ Workload 3: FlashAttention 4D Causal + Sliding-Window Verification


def _build_flashattention_queries() -> Callable[[], list[bool]]:
    """4D (batch, head, q, k) FlashAttention causal & sliding-window obligations."""
    full_qk = isl.Set(
        "[b, h, n] -> { [bi, hi, i, j] : "
        "0 <= bi < b and 0 <= hi < h and 0 <= i < n and 0 <= j < n }"
    )
    causal = isl.Set(
        "[b, h, n] -> { [bi, hi, i, j] : "
        "0 <= bi < b and 0 <= hi < h and 0 <= i < n and 0 <= j <= i }"
    )
    windows = [
        isl.Set(
            f"[b, h, n] -> {{ [bi, hi, i, j] : "
            f"0 <= bi < b and 0 <= hi < h and 0 <= i < n and "
            f"0 <= j <= i and i - {w} < j }}"
        )
        for w in (32, 64, 128, 256)
    ]
    # Online-softmax running-max dependence across KV blocks: j < j'
    sched_fa = isl.Map(
        "[b, h, n] -> { [bi, hi, i, j] -> [bi, hi, i, jo, ji] : "
        "jo = floord(j, 64) and ji = j - 64*jo and "
        "0 <= bi < b and 0 <= hi < h and 0 <= i < n and 0 <= j <= i }"
    )
    dep_kv = isl.Map(
        "[b, h, n] -> { [bi, hi, i, j] -> [bi, hi, i, j'] : "
        "0 <= bi < b and 0 <= hi < h and 0 <= i < n and 0 <= j < j' <= i }"
    )
    reidx_kv = isl.Map(
        "[b, h, n] -> { [bi, hi, i, j] -> [bi, hi, i, jo, ji] : "
        "jo = floord(j, 64) and ji = j - 64*jo }"
    )

    def run() -> list[bool]:
        verdicts: list[bool] = [
            not is_empty(causal),
            bool(is_subset(causal, full_qk)),
            bool(is_bijective(sched_fa)),
            bool(is_bijection_on(reidx_kv, causal)),
            bool(is_monotone(sched_fa, dep_kv)),
        ]
        for idx, win in enumerate(windows):
            verdicts.append(not is_empty(win))
            verdicts.append(bool(is_subset(win, causal)))
            verdicts.append(bool(is_subset(win, full_qk)))
            if idx > 0:
                verdicts.append(bool(is_subset(windows[idx - 1], win)))
        return verdicts

    return run


# }}}


# {{{ Workload 4: 6D Separable Multi-Axis Product Domains & Maps


def _build_separable_6d_queries() -> Callable[[], list[bool]]:
    """6D separable domains mixing (b,h) boxes, (i,j) coupled skews, (k,l) windows."""
    # Coupled skew `i + j < m` prevents Tier 1/2 from deciding jointly, so
    # Tier 3 factors the 6D joint polyhedron into tiny 1D/2D sub-problems!
    pairs: list[tuple[isl.Set, isl.Set]] = []
    for w in (8, 16, 32):
        s_a = isl.Set(
            f"[b, h, m, n] -> {{ [bi, hi, i, j, k, l] : "
            f"0 <= bi < b and 0 <= hi < h and "
            f"0 <= i < m and 0 <= j < m and i + j < m and "
            f"0 <= k < n and 0 <= l <= k and k - {w} < l }}"
        )
        s_b = isl.Set(
            "[b, h, m, n] -> { [bi, hi, i, j, k, l] : "
            "0 <= bi < b and 0 <= hi < h and "
            "0 <= i < m and 0 <= j < m and i + j < m + 2 and "
            "0 <= k < n and 0 <= l <= k }"
        )
        pairs.append((s_a, s_b))

    # Non-parametric 6D refuted separable subset (constructs 6D witness in Tier 3)
    ref_small = isl.Set(
        "{ [bi, hi, i, j, k, l] : "
        "0 <= bi < 8 and 0 <= hi < 8 and "
        "0 <= i < 16 and 0 <= j < 16 and i + j < 16 and "
        "0 <= k < 16 and 0 <= l <= k }"
    )
    ref_large = isl.Set(
        "{ [bi, hi, i, j, k, l] : "
        "0 <= bi < 8 and 0 <= hi < 8 and "
        "0 <= i < 16 and 0 <= j < 16 and i + j < 12 and "
        "0 <= k < 16 and 0 <= l < 16 }"
    )
    sep_map = isl.Map(
        "{ [bi, hi, i, k, l] -> [bi, hi, io, ii, 2*k + l, k + l] : "
        "0 <= bi < 8 and 0 <= hi < 8 and 0 <= i < 64 and "
        "io = floord(i, 8) and ii = i - 8*io and "
        "0 <= k < 16 and 0 <= l < 16 }"
    )
    sep_map_6d = isl.Map(
        "[b, h, m, n] -> { "
        "[bi, hi, i, j, k, l] -> [bi, hi, io, ii, jo, ji, k + l, l] : "
        "0 <= bi < b and 0 <= hi < h and "
        "0 <= i < m and io = floord(i, 16) and ii = i - 16*io and "
        "0 <= j < m and jo = floord(j, 16) and ji = j - 16*jo and "
        "0 <= k < n and 0 <= l <= k }"
    )

    def run() -> list[bool]:
        verdicts: list[bool] = []
        for s_a, s_b in pairs:
            verdicts.append(not is_empty(s_a))
            verdicts.append(bool(is_subset(s_a, s_b)))
        verdicts.append(bool(is_subset(ref_small, ref_large)))
        verdicts.append(bool(is_bijective(sep_map)))
        verdicts.append(bool(is_bijective(sep_map_6d)))
        return verdicts

    return run


# }}}


# {{{ End-to-End Real Loopty Schedule Sanity Check


def _verify_real_loopty_schedules() -> tuple[dict[str, Any], int]:
    """Verify real Loopty Schedule objects end-to-end under both modes."""

    def build_and_check() -> list[tuple[str, str]]:
        s_gemm = (
            Schedule(_gemm_kernel)
            .tile(_gemm_kernel.i, _gemm_kernel.j, 16, 16)
            .split(_gemm_kernel.t, 8)
            .interchange(_gemm_kernel.i.inner, _gemm_kernel.t.outer)
            .parallel(_gemm_kernel.i.outer)
        )
        s_stencil = (
            Schedule(_stencil_3d_kernel)
            .tile(_stencil_3d_kernel.ix, _stencil_3d_kernel.iy, 8, 8)
            .split(_stencil_3d_kernel.iz, 4)
            .parallel(_stencil_3d_kernel.ix.outer)
        )
        assert s_gemm.buildable[0], s_gemm.buildable[1]
        assert s_stencil.buildable[0], s_stencil.buildable[1]
        facts = [
            (f.kind, f.status.value) for s in (s_gemm, s_stencil) for f in s.facts()
        ]
        assert not any(st == Status.REFUTED.value for _, st in facts)
        return facts

    os.environ[ENV_ISL_FASTPATHS] = "0"
    reset_oracle_fastpath_stats(clear_cache=True)
    base_facts = build_and_check()

    os.environ[ENV_ISL_FASTPATHS] = "1"
    reset_oracle_fastpath_stats(clear_cache=True)
    fast_facts = build_and_check()
    stats = oracle_fastpath_stats()
    disagreements = 0 if base_facts == fast_facts else 1
    return stats, disagreements


# }}}


def _benchmark_workload(
    name: str,
    fn: Callable[[], list[bool]],
    *,
    repeats: int = 30,
) -> WorkloadResult:
    # 1. Baseline: Tier 4 exact ISL
    os.environ[ENV_ISL_FASTPATHS] = "0"
    reset_oracle_fastpath_stats(clear_cache=True)
    expected = fn()  # warm up + capture ground-truth verdicts
    t0 = time.perf_counter()
    for _ in range(repeats):
        fn()
    baseline_ms = (time.perf_counter() - t0) * 1000.0 / repeats

    # 2. Timsort Tiers (Cold Cache: pure algorithmic Tiers 0-3 every iteration)
    os.environ[ENV_ISL_FASTPATHS] = "1"
    reset_oracle_fastpath_stats(clear_cache=True)
    actual_cold = fn()
    cold_stats = oracle_fastpath_stats()
    disagreements = sum(1 for a, b in zip(expected, actual_cold, strict=True) if a != b)

    t0 = time.perf_counter()
    for _ in range(repeats):
        clear_oracle_fastpath_cache()
        fn()
    timsort_cold_ms = (time.perf_counter() - t0) * 1000.0 / repeats

    # 3. Timsort Tiers (Warm Session: realistic schedule-exploration reuse)
    reset_oracle_fastpath_stats(clear_cache=True)
    actual_warm_0 = fn()
    disagreements += sum(
        1 for a, b in zip(expected, actual_warm_0, strict=True) if a != b
    )
    t0 = time.perf_counter()
    for _ in range(repeats):
        fn()
    timsort_warm_ms = (time.perf_counter() - t0) * 1000.0 / repeats
    warm_stats = oracle_fastpath_stats()

    return WorkloadResult(
        name=name,
        queries=len(expected),
        disagreements=disagreements,
        baseline_ms=baseline_ms,
        timsort_cold_ms=timsort_cold_ms,
        timsort_warm_ms=timsort_warm_ms,
        cold_stats=cold_stats,
        warm_stats=warm_stats,
    )


def main() -> None:
    workloads = [
        ("1. Matmul Tiling (3D->6D)", _build_matmul_queries()),
        ("2. 3D FMM Stencil & Tri", _build_fmm_queries()),
        ("3. FlashAttention Causal+Win", _build_flashattention_queries()),
        ("4. 6D Separable Products", _build_separable_6d_queries()),
    ]

    results = [_benchmark_workload(name, fn, repeats=30) for name, fn in workloads]
    e2e_stats, e2e_disagree = _verify_real_loopty_schedules()

    print("=" * 98)
    print("Self-Hosting IslOracle Timsort-Tier Fast-Path Case Study (A/B Benchmark)")
    print("=" * 98)
    hdr = (
        f"{'Workload':<29} {'Q':>3} {'Err':>3} "
        f"{'Base(ms)':>9} {'Cold(ms)':>9} {'Cold x':>7} "
        f"{'Warm(ms)':>9} {'Warm x':>7} {'Hit%':>6}  {'T0/T1/T2/T3/T4'}"
    )
    print(hdr)
    print("-" * 98)

    tot_base = 0.0
    tot_cold = 0.0
    tot_warm = 0.0
    tot_err = e2e_disagree
    tot_hits = 0
    tot_q = 0

    for r in results:
        st = r.cold_stats
        tiers = (
            f"{st['tier0']}/{st['tier1']}/{st['tier2']}/{st['tier3']}/{st['tier4_isl']}"
        )
        print(
            f"{r.name:<29} {r.queries:>3} {r.disagreements:>3} "
            f"{r.baseline_ms:>9.3f} {r.timsort_cold_ms:>9.3f} {r.cold_speedup:>6.2f}x "
            f"{r.timsort_warm_ms:>9.3f} {r.warm_speedup:>6.2f}x "
            f"{st['hit_rate'] * 100:>5.1f}%  {tiers}"
        )
        tot_base += r.baseline_ms
        tot_cold += r.timsort_cold_ms
        tot_warm += r.timsort_warm_ms
        tot_err += r.disagreements
        tot_hits += st["fastpath_hits"]
        tot_q += st["total"]

    print("-" * 98)
    overall_cold = tot_base / tot_cold if tot_cold > 0 else 0.0
    overall_warm = tot_base / tot_warm if tot_warm > 0 else 0.0
    overall_hit = (tot_hits / tot_q * 100.0) if tot_q else 0.0
    print(
        f"{'TOTAL (4 workloads)':<29} {tot_q:>3} {tot_err:>3} "
        f"{tot_base:>9.3f} {tot_cold:>9.3f} {overall_cold:>6.2f}x "
        f"{tot_warm:>9.3f} {overall_warm:>6.2f}x {overall_hit:>5.1f}%"
    )
    print("=" * 98)
    print(
        f"Real Loopty Schedule E2E (GEMM + 3D Stencil): "
        f"disagreements={e2e_disagree}, total={e2e_stats['total']}, "
        f"hit_rate={e2e_stats['hit_rate'] * 100:.1f}%, "
        f"T0/T1/T2/T3/T4="
        f"{e2e_stats['tier0']}/{e2e_stats['tier1']}/{e2e_stats['tier2']}/"
        f"{e2e_stats['tier3']}/{e2e_stats['tier4_isl']}"
    )
    assert tot_err == 0, f"soundness violation: {tot_err} disagreements!"


if __name__ == "__main__":
    main()
