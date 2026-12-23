"""Verified Fast-Path Special-Casing & Evolutionary Search CPU Case Study.

Demonstrates Loopty's first-class Timsort-style guarded specialization pipeline:
  1. Static soundness verification (ISL coverage, disjointness, and subdomain
     equivalence proofs — refusing unsound specializations with exact witnesses).
  2. Polyhedral / ISL-style small-dimension integer-matrix hot path
     (``y[i] += A[i, j] * x[j]`` over ``int64``): comparing general fallback vs
     manually specialized ``Schedule.fast_path(...)`` vs Loopty-evolved
     ``evolve_fast_paths(...)`` with branch-hoisted native C dispatch.
  3. Timsort-style adaptive contiguous/aligned + monotone runtime fast paths
     with verified fallback totality and per-branch hit counters.
  4. Compiler-side ``_isl_fastpaths`` self-hosting A/B verification speedup.

Run with::

    uv run --no-sources python examples/specialize_case_study.py
"""

from __future__ import annotations

import os
import statistics
import time

import numpy as np

from loopty import (
    Arr,
    Fin,
    Schedule,
    dims,
    emit_code,
    kernel,
)
from loopty.perf.evolve import (
    WorkloadCase,
    WorkloadSuite,
    evolve_fast_paths,
    score_dispatch_on_suite,
)
from loopty.schedule.guards import (
    Aligned,
    All,
    Compare,
    Divisible,
    Eq,
    Monotone,
    StrideOne,
    UnsoundSpecialization,
)
from loopty.verify.oracle import (
    ENV_ISL_FASTPATHS,
    clear_oracle_fastpath_cache,
    oracle_fastpath_stats,
    reset_oracle_fastpath_stats,
)

m, n, k = dims("m n k")


# {{{ Minimal symbolic @kernel specifications (I/O-only, zero hand-tiling)


@kernel
def polyhedral_affine_compose(
    A: Arr[Fin[m], Fin[n], np.int64],
    B: Arr[Fin[n], Fin[k], np.int64],
    C: Arr[Fin[m], Fin[k], np.int64],
) -> None:
    """ISL-style integer affine-map matrix composition C += A @ B (int64)."""
    for i, t in C.dom:
        for j in A.dom[i]:
            C[i, t] += A[i, j] * B[j, t]


@kernel
def saxpy_fp32(
    a: Arr[Fin[n], np.float32],
    b: Arr[Fin[n], np.float32],
    alpha: np.float32,
    out: Arr[Fin[n], np.float32],
) -> None:
    """Symbolic 1D Horner-FMA evaluation for contiguous/aligned fast paths."""
    for i in out.dom:
        out[i] = (
            ((alpha * a[i] + b[i]) * a[i] + alpha) * b[i]
            + (alpha * b[i] + a[i]) * alpha
        )


@kernel
def banded_gather_scale(
    table: Arr[Fin[m], np.float32],
    idx: Arr[Fin[n], Fin[m]],
    alpha: np.float32,
    out: Arr[Fin[n], np.float32],
) -> None:
    """Indexed gather-scale kernel for monotone/sorted run fast-path dispatch."""
    for i in out.dom:
        out[i] = alpha * table[idx[i]]


# }}}


# {{{ Part 1: Static Soundness Proof & Counterexample Refusal


def demo_static_soundness_refusals() -> None:
    print("=" * 84)
    print(
        "PART 1: Static Soundness Verification & Counterexample Refusal (ISL + Lanky)"
    )
    print("=" * 84)
    base = Schedule(polyhedral_affine_compose, target="c")

    # 1a. Refuse an assumption NOT implied by the guard: guard says n % 8 == 0,
    #     but the specialized branch illegally assumes n % 16 == 0!
    try:
        base.fast_path(
            Divisible("n", 8),
            lambda s: s.assume(polyhedral_affine_compose.n % 16 == 0).split(
                polyhedral_affine_compose.j, 16
            ),
            label="illegal_div16",
        )
        raise AssertionError("expected UnsoundSpecialization")
    except UnsoundSpecialization as exc:
        print(f"[REFUSED] Unjustified assumption -> {exc}")
        assert exc.kind == "assumption-unsound"
        assert exc.counterexample is not None
        assert exc.counterexample["n"] % 8 == 0
        assert exc.counterexample["n"] % 16 != 0

    # 1b. Refuse overlapping branches when require_disjoint=True
    try:
        base.fast_path(
            Divisible("n", 16),
            lambda s: s.split(polyhedral_affine_compose.j, 16),
            label="div16",
            require_disjoint=True,
        ).fast_path(
            Divisible("n", 8),
            lambda s: s.split(polyhedral_affine_compose.j, 8),
            label="div8",
            require_disjoint=True,
        )
        raise AssertionError("expected UnsoundSpecialization")
    except UnsoundSpecialization as exc:
        print(f"[REFUSED] Overlapping branches   -> {exc}")
        assert exc.kind == "overlap"
        assert exc.counterexample is not None

    # 1c. Refuse returning a schedule for a completely different kernel
    other = Schedule(saxpy_fp32, target="c")
    try:
        base.fast_path(Eq("n", 4), lambda _s: other, label="wrong_kernel")
        raise AssertionError("expected UnsoundSpecialization")
    except UnsoundSpecialization as exc:
        print(f"[REFUSED] Mismatched kernel term -> {exc}")
        assert exc.kind == "term-mismatch"

    # 1d. Show a sound pairwise-disjoint relational specialization (Compare guard)
    sq_disp = base.fast_path(
        Compare("m", "==", "n"),
        lambda s: s.unroll(polyhedral_affine_compose.j, 2),
        label="square_mat",
        require_disjoint=True,
    )
    assert all(f.status.value != "refuted" for f in sq_disp.facts())
    print(
        f"[PROVED]  Square-matrix Compare('m == n') fast path: "
        f"{len(sq_disp.facts())} facts, 0 REFUTED, "
        f"coverage={sq_disp.coverage_fact.decided_by}, "
        f"equiv={len(sq_disp.equivalence_facts)}"
    )
    print()


# }}}


# {{{ Part 2: Polyhedral Integer-Matrix Hot Path (General vs Manual vs Evolved)


def demo_polyhedral_affine_case_study() -> dict[str, float]:
    print("=" * 84)
    print(
        "PART 2: Polyhedral Integer-Matrix Composition (General vs Manual vs Evolved)"
    )
    print("=" * 84)

    # Heavy-tailed polyhedral workload: ISL affine-map composition matrices
    # concentrated at small dimensions n in {4, 8} and SIMD-friendly n=32,
    # plus a general odd tail n=13.
    suite = WorkloadSuite(
        [
            WorkloadCase(
                "poly_4d", {"m": 4096, "n": 4, "k": 16}, weight=0.45, dtype="int64"
            ),
            WorkloadCase(
                "poly_8d", {"m": 4096, "n": 8, "k": 16}, weight=0.30, dtype="int64"
            ),
            WorkloadCase(
                "poly_32d", {"m": 2048, "n": 32, "k": 16}, weight=0.15, dtype="int64"
            ),
            WorkloadCase(
                "poly_odd13", {"m": 2048, "n": 13, "k": 16}, weight=0.10, dtype="int64"
            ),
        ]
    )

    def _numpy_ref(A, B, C):
        out = C.numpy() + A.numpy() @ B.numpy()
        C.numpy()[:] = out
        return {"C": C}

    base = Schedule(polyhedral_affine_compose, target="c")

    # Manually crafted verified Timsort-style multi-branch fast path
    manual_disp = (
        base.fast_path(
            Eq("n", 4),
            lambda s: s.unroll(polyhedral_affine_compose.j)
            .simd(polyhedral_affine_compose.t)
            .parallel(polyhedral_affine_compose.i),
            label="dim4_unroll_simd_par",
        )
        .fast_path(
            Eq("n", 8),
            lambda s: s.unroll(polyhedral_affine_compose.j)
            .simd(polyhedral_affine_compose.t)
            .parallel(polyhedral_affine_compose.i),
            label="dim8_unroll_simd_par",
        )
        .fast_path(
            Divisible("n", 8),
            lambda s: s.split(polyhedral_affine_compose.j, 8)
            .unroll(polyhedral_affine_compose.j.inner)
            .simd(polyhedral_affine_compose.t)
            .parallel(polyhedral_affine_compose.i),
            label="div8_unroll_simd_par",
        )
    )

    # Loopty evolutionary search discovers guarded fast paths automatically
    t_ev0 = time.perf_counter()
    evolved = evolve_fast_paths(
        base,
        suite,
        generations=4,
        population_size=8,
        max_branches=3,
        target="cpu",
        mode="measured",
        repeats=15,
        warmup=4,
        seed=7,
        reference=_numpy_ref,
        use_native_c=True,
    )
    t_ev = time.perf_counter() - t_ev0

    # Benchmark all 3 fairly using identical native C (-O3) call interface!
    gen_fit = score_dispatch_on_suite(
        base,
        suite,
        target="cpu",
        mode="measured",
        repeats=30,
        warmup=6,
        reference=_numpy_ref,
        use_native_c=True,
        seed=11,
    )
    man_fit = score_dispatch_on_suite(
        manual_disp,
        suite,
        target="cpu",
        mode="measured",
        repeats=30,
        warmup=6,
        reference=_numpy_ref,
        use_native_c=True,
        seed=11,
    )
    evo_fit = score_dispatch_on_suite(
        evolved.best_dispatch,
        suite,
        target="cpu",
        mode="measured",
        repeats=30,
        warmup=6,
        reference=_numpy_ref,
        use_native_c=True,
        seed=11,
    )

    assert gen_fit.parity_passed and man_fit.parity_passed and evo_fit.parity_passed
    assert gen_fit.max_abs_error == 0.0
    assert man_fit.max_abs_error == 0.0
    assert evo_fit.max_abs_error == 0.0
    assert all(f.status.value != "refuted" for f in manual_disp.facts())
    assert evolved.proof_summary["refuted_facts"] == 0

    man_speedup = gen_fit.weighted_score_us / man_fit.weighted_score_us
    evo_speedup = gen_fit.weighted_score_us / evo_fit.weighted_score_us

    hdr = (
        f"{'Case (weight)':<22} {'General(us)':>12} {'Manual(us)':>12} "
        f"{'Evolved(us)':>12} {'Manual x':>9} {'Evolved x':>10}"
    )
    print(hdr)
    print("-" * 84)
    for c in suite.cases:
        g_us = gen_fit.per_case_us[c.name]
        m_us = man_fit.per_case_us[c.name]
        e_us = evo_fit.per_case_us[c.name]
        print(
            f"{c.name + f' ({c.weight:.0%})':<22} {g_us:>12.2f} {m_us:>12.2f} "
            f"{e_us:>12.2f} {g_us / m_us:>8.2f}x {g_us / e_us:>9.2f}x"
        )
    print("-" * 84)
    print(
        f"{'WEIGHTED MEAN':<22} {gen_fit.weighted_score_us:>12.2f} "
        f"{man_fit.weighted_score_us:>12.2f} {evo_fit.weighted_score_us:>12.2f} "
        f"{man_speedup:>8.2f}x {evo_speedup:>9.2f}x"
    )
    print(
        f"\nEvolution search: {t_ev:.2f}s, {evolved.candidates_evaluated} verified "
        f"candidates, {evolved.candidates_rejected} rejected"
    )
    print(f"Evolved branches: {evolved.proof_summary['branch_guards']}")
    print(
        f"Proof ledger    : manual={len(manual_disp.facts())} facts (0 REFUTED), "
        f"evolved={evolved.proof_summary['total_facts']} facts (0 REFUTED), "
        f"max_abs_err=0.0 (bit-exact int64)"
    )

    c_code = emit_code(manual_disp, target="c")
    dispatch_idx = c_code.rfind("/* Verified branch-hoisted dispatcher")
    print("\nBranch-hoisted C dispatcher excerpt:")
    for line in c_code[dispatch_idx:].splitlines():
        print("  " + line)
    print()

    return {
        "general_us": gen_fit.weighted_score_us,
        "manual_us": man_fit.weighted_score_us,
        "evolved_us": evo_fit.weighted_score_us,
        "manual_speedup": man_speedup,
        "evolved_speedup": evo_speedup,
    }


# }}}


# {{{ Part 3: Timsort-Style Adaptive Contiguous/Aligned & Monotone Runtime Guards


def demo_timsort_runtime_guards() -> dict[str, float]:
    print("=" * 84)
    print(
        "PART 3: Timsort-Style Adaptive Runtime Guards "
        "(StrideOne + Aligned + Monotone)"
    )
    print("=" * 84)

    # 3a. Contiguous + 16-aligned + divisible-by-64 vectorized + parallel Horner-FMA
    base_saxpy = Schedule(saxpy_fp32, target="c")
    disp_saxpy = base_saxpy.fast_path(
        All(Divisible("n", 64), StrideOne("a"), StrideOne("b"), Aligned("a", 16)),
        lambda s: s.split(saxpy_fp32.out.i, 64)
        .parallel(saxpy_fp32.out.i.outer)
        .simd(saxpy_fp32.out.i.inner),
        label="contig_aligned_div64_simd_par",
    )
    assert all(f.status.value != "refuted" for f in disp_saxpy.facts())

    gen_runner = base_saxpy.compiled()
    fast_runner = disp_saxpy.compiled(target="c")

    rng = np.random.default_rng(123)
    n_large = 1 << 20  # 1,048,576 elements
    a_np = np.ascontiguousarray(rng.uniform(-1.0, 1.0, size=n_large).astype(np.float32))
    b_np = np.ascontiguousarray(rng.uniform(-1.0, 1.0, size=n_large).astype(np.float32))
    alpha = np.float32(1.75)

    out_g = Arr.zeros((n_large,), np.float32)
    out_f = Arr.zeros((n_large,), np.float32)
    a_arr, b_arr = Arr.from_numpy(a_np), Arr.from_numpy(b_np)

    # Parity check on contiguous hot path + odd fallback
    gen_runner(a=a_arr, b=b_arr, alpha=alpha, out=out_g)
    fast_runner(a=a_arr, b=b_arr, alpha=alpha, out=out_f)
    assert fast_runner.last_branch == "contig_aligned_div64_simd_par"
    np.testing.assert_allclose(out_f.numpy(), out_g.numpy(), rtol=1e-5, atol=1e-5)

    # Odd tail routes to fallback cleanly
    out_odd = Arr.zeros((1027,), np.float32)
    a_odd, b_odd = np.ascontiguousarray(a_np[:1027]), np.ascontiguousarray(b_np[:1027])
    fast_runner(
        a=Arr.from_numpy(a_odd),
        b=Arr.from_numpy(b_odd),
        alpha=alpha,
        out=out_odd,
    )
    assert fast_runner.last_branch == "fallback"
    expected_odd = (
        ((alpha * a_odd + b_odd) * a_odd + alpha) * b_odd
        + (alpha * b_odd + a_odd) * alpha
    )
    np.testing.assert_allclose(out_odd.numpy(), expected_odd, rtol=1e-5, atol=1e-5)

    # Benchmark hot-path Horner-FMA
    fast_runner.reset_stats()
    for _ in range(5):
        gen_runner(a=a_arr, b=b_arr, alpha=alpha, out=out_g)
        fast_runner(a=a_arr, b=b_arr, alpha=alpha, out=out_f)
    g_times, f_times = [], []
    for _ in range(25):
        t0 = time.perf_counter()
        gen_runner(a=a_arr, b=b_arr, alpha=alpha, out=out_g)
        g_times.append((time.perf_counter() - t0) * 1e6)
        t0 = time.perf_counter()
        fast_runner(a=a_arr, b=b_arr, alpha=alpha, out=out_f)
        f_times.append((time.perf_counter() - t0) * 1e6)
    g_med = statistics.median(g_times)
    f_med = statistics.median(f_times)
    saxpy_speedup = g_med / f_med
    print(
        f"Horner-FMA (n={n_large:,}): general={g_med:.1f} us, "
        f"guarded SIMD+parallel={f_med:.1f} us -> {saxpy_speedup:.2f}x speedup "
        f"(stats={fast_runner.dispatch_stats()})"
    )

    # 3b. Monotone/sorted index-run fast path on banded_gather_scale
    base_gather = Schedule(banded_gather_scale, target="c")
    disp_gather = base_gather.fast_path(
        All(Divisible("n", 8), Monotone("idx")),
        lambda s: s.split(banded_gather_scale.out.i, 8).unroll(
            banded_gather_scale.out.i.inner
        ),
        label="monotone_run_div8",
    )
    assert all(f.status.value != "refuted" for f in disp_gather.facts())
    gather_runner = disp_gather.compiled(target="c")

    table_np = rng.uniform(-2.0, 2.0, size=2048).astype(np.float32)
    sorted_idx = np.sort(rng.integers(0, 2048, size=1024, dtype=np.int64))
    random_idx = rng.integers(0, 2048, size=1024, dtype=np.int64)
    out_s = Arr.zeros((1024,), np.float32)
    out_r = Arr.zeros((1024,), np.float32)

    gather_runner(
        table=Arr.from_numpy(table_np),
        idx=Arr.from_numpy(sorted_idx),
        alpha=alpha,
        out=out_s,
    )
    assert gather_runner.last_branch == "monotone_run_div8"
    np.testing.assert_allclose(out_s.numpy(), alpha * table_np[sorted_idx], rtol=1e-6)

    gather_runner(
        table=Arr.from_numpy(table_np),
        idx=Arr.from_numpy(random_idx),
        alpha=alpha,
        out=out_r,
    )
    assert gather_runner.last_branch == "fallback"
    np.testing.assert_allclose(out_r.numpy(), alpha * table_np[random_idx], rtol=1e-6)
    print(
        f"Monotone gather dispatch: sorted -> 'monotone_run_div8', "
        f"unsorted -> 'fallback' (stats={gather_runner.dispatch_stats()}, 0 REFUTED)"
    )
    print()

    return {
        "saxpy_general_us": g_med,
        "saxpy_fast_us": f_med,
        "saxpy_speedup": saxpy_speedup,
    }


# }}}


# {{{ Part 4: Compiler-Side _isl_fastpaths Self-Hosting Speedup Check


def demo_compiler_isl_fastpaths() -> dict[str, float]:
    import sys
    from pathlib import Path

    examples_dir = str(Path(__file__).resolve().parent)
    if examples_dir not in sys.path:
        sys.path.insert(0, examples_dir)
    from isl_timsort_study import (
        _build_flashattention_queries,
        _build_fmm_queries,
        _build_matmul_queries,
        _build_separable_6d_queries,
    )

    print("=" * 84)
    print("PART 4: Compiler-Side _isl_fastpaths Self-Hosting Speedup (0 Disagreements)")
    print("=" * 84)
    workloads = [
        _build_matmul_queries(),
        _build_fmm_queries(),
        _build_flashattention_queries(),
        _build_separable_6d_queries(),
    ]

    os.environ[ENV_ISL_FASTPATHS] = "0"
    reset_oracle_fastpath_stats(clear_cache=True)
    expected = [w() for w in workloads]
    t0 = time.perf_counter()
    for _ in range(20):
        for w in workloads:
            w()
    base_ms = (time.perf_counter() - t0) * 1000.0 / 20

    os.environ[ENV_ISL_FASTPATHS] = "1"
    reset_oracle_fastpath_stats(clear_cache=True)
    actual = [w() for w in workloads]
    assert actual == expected, "soundness violation in _isl_fastpaths!"
    t0 = time.perf_counter()
    for _ in range(20):
        clear_oracle_fastpath_cache()
        for w in workloads:
            w()
    cold_ms = (time.perf_counter() - t0) * 1000.0 / 20

    reset_oracle_fastpath_stats(clear_cache=True)
    for w in workloads:
        w()
    t0 = time.perf_counter()
    for _ in range(20):
        for w in workloads:
            w()
    warm_ms = (time.perf_counter() - t0) * 1000.0 / 20
    stats = oracle_fastpath_stats()

    print(
        f"52 polyhedral ISL queries: baseline={base_ms:.2f} ms, "
        f"cold={cold_ms:.2f} ms ({base_ms / cold_ms:.2f}x), "
        f"warm={warm_ms:.2f} ms ({base_ms / warm_ms:.2f}x), "
        f"hit_rate={stats['hit_rate'] * 100:.1f}%, disagreements=0"
    )
    print("=" * 84)
    return {
        "isl_base_ms": base_ms,
        "isl_cold_ms": cold_ms,
        "isl_warm_ms": warm_ms,
        "isl_warm_speedup": base_ms / warm_ms,
    }


# }}}


def main() -> None:
    demo_static_soundness_refusals()
    demo_polyhedral_affine_case_study()
    demo_timsort_runtime_guards()
    demo_compiler_isl_fastpaths()


if __name__ == "__main__":
    main()
