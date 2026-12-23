# ruff: noqa: F821
"""Tests for verified fast-path specialization, codegen, and evolutionary search.

Covers:
1. Extended guards (``Compare``, ``LinearGuard``, ``Aligned``, ``Monotone``) and
   ISL counterexample witness helpers (``covers_all_witness``, ``disjoint_witness``).
2. Static soundness verification & ``UnsoundSpecialization`` refusals with exact
   ISL counterexamples (unjustified assumptions, overlapping branches under
   ``require_disjoint=True``, and mismatched kernel terms).
3. First-class ``Schedule.fast_path`` / ``loopty.ir.specialize`` / top-level lazy
   exports with strict lazy-import boundary preservation.
4. Branch-hoisted codegen (``emit_code`` for C, Wasm, OpenCL) and zero-Python
   ``DispatchSchedule.compile_c()`` (``NativeCDispatch``) bit-for-bit parity.
5. Evolutionary search integration: ``legal_moves(..., suite=...)``,
   ``mutate_dispatch``, ``crossover_dispatch``, ``score_dispatch_on_suite``
   (both ``roofline`` and ``measured`` modes), and end-to-end
   ``evolve_fast_paths`` with ``0 REFUTED`` obligations and verified parity.
6. Compiler-side ``_isl_fastpaths`` direct DBM subsumption, Tier-3 direct
   subsumption, and cached refuted subset witness soundness.
"""

from __future__ import annotations

import subprocess
import sys

import islpy as isl
import numpy as np
import pytest

from loopty import (
    Arr,
    Fin,
    Schedule,
    dims,
    emit_code,
    kernel,
)
from loopty.perf.evolve import (
    EvolutionResult,
    WorkloadCase,
    WorkloadFitness,
    WorkloadSuite,
    crossover_dispatch,
    evolve_fast_paths,
    legal_moves,
    mutate_dispatch,
    score_dispatch_on_suite,
)
from loopty.schedule.guards import (
    Aligned,
    All,
    Compare,
    DispatchSchedule,
    Divisible,
    Eq,
    LinearGuard,
    Monotone,
    NativeCDispatch,
    RangeBound,
    UnsoundSpecialization,
    covers_all_witness,
    disjoint_witness,
    fast_path,
)
from loopty.verify.oracle import (
    ENV_ISL_FASTPATHS,
    is_subset,
    oracle_fastpath_stats,
    reset_oracle_fastpath_stats,
)

m, n = dims("m n")


@kernel
def _poly_affine_dot(
    A: Arr[Fin[m], Fin[n], np.int64],
    x: Arr[Fin[n], np.int64],
    y: Arr[Fin[m], np.int64],
) -> None:
    for i in y.dom:
        for j in x.dom:
            y[i] += A[i, j] * x[j]


@kernel
def _saxpy_1d(
    a: Arr[Fin[n], np.float32],
    b: Arr[Fin[n], np.float32],
    alpha: np.float32,
    out: Arr[Fin[n], np.float32],
) -> None:
    for i in out.dom:
        out[i] = alpha * a[i] + b[i]


@kernel
def _gather_monotone(
    table: Arr[Fin[m], np.float32],
    idx: Arr[Fin[n], Fin[m]],
    out: Arr[Fin[n], np.float32],
) -> None:
    for i in out.dom:
        out[i] = table[idx[i]]


# {{{ 1. Extended guards, witnesses, and lazy-import boundary


def test_lazy_import_boundary_preserved_for_new_exports() -> None:
    probe = """import sys
import loopty
import loopty.schedule.guards
import loopty.perf.evolve
from loopty.schedule.guards import (
    Aligned,
    Compare,
    DispatchSchedule,
    LinearGuard,
    Monotone,
    NativeCDispatch,
    UnsoundSpecialization,
    fast_path,
    specialize_when,
)
from loopty.perf.evolve import (
    EvolutionResult,
    WorkloadFitness,
    crossover_dispatch,
    evolve_fast_paths,
    mutate_dispatch,
    score_dispatch_on_suite,
)
bad = [
    mod
    for mod in ("loopy", "islpy", "pyopencl", "lanky", "numpy")
    if mod in sys.modules
]
assert not bad, f"eager heavy imports detected: {bad}"
"""
    subprocess.run([sys.executable, "-c", probe], check=True)


def test_extended_guards_compare_linear_aligned_monotone_and_witnesses() -> None:
    # Compare (Presburger-exact)
    g_sq = Compare("m", "==", "n")
    g_lt = Compare("m", "<=", 16)
    assert g_sq.is_presburger is True
    assert g_sq.eval_runtime({"m": 8, "n": 8}) is True
    assert g_sq.eval_runtime({"m": 8, "n": 4}) is False
    assert g_sq.to_c_expr() == "(m == n)"
    assert g_sq.to_isl_constraints(["m", "n"]) == "(m = n)"
    assert g_lt.eval_runtime({"m": 16}) is True
    assert g_lt.eval_runtime({"m": 17}) is False

    # LinearGuard (Presburger-exact)
    g_lin = LinearGuard({"m": 1, "n": 1}, rhs=32, op="<=")
    assert g_lin.is_presburger is True
    assert g_lin.eval_runtime({"m": 16, "n": 16}) is True
    assert g_lin.eval_runtime({"m": 17, "n": 16}) is False
    assert g_lin.to_c_expr() == "((m + n) <= 32)"
    assert g_lin.to_isl_constraints(["m", "n"]) == "(m + n <= 32)"

    # ISL witness helpers: exact gap and overlap counterexamples
    ok_cov, gap = covers_all_witness(
        [RangeBound("n", lo=0, hi=7), RangeBound("n", lo=9)], ["n"]
    )
    assert ok_cov is False
    assert gap == {"n": 8}

    ok_disj, overlap = disjoint_witness(Divisible("n", 16), Divisible("n", 8), ["n"])
    assert ok_disj is False
    assert overlap is not None and overlap["n"] % 16 == 0

    ok_disj2, overlap2 = disjoint_witness(
        Compare("m", "<", "n"), Compare("m", ">=", "n"), ["m", "n"]
    )
    assert ok_disj2 is True and overlap2 is None

    # Aligned (runtime-only)
    buf = np.zeros(64, dtype=np.float32)
    g_al = Aligned("a", 4)
    assert g_al.is_presburger is False
    assert g_al.to_c_expr() is None
    assert g_al.eval_runtime({"a": buf}) is True
    assert g_al.eval_runtime({"a": Arr.from_numpy(buf)}) is True
    with pytest.raises(ValueError, match="power of two"):
        Aligned("a", 12)

    # Monotone (Timsort-style runtime check)
    g_mono = Monotone("idx")
    g_strict = Monotone("idx", strict=True)
    g_desc = Monotone("idx", descending=True)
    assert g_mono.is_presburger is False
    assert g_mono.to_c_expr() is None
    assert g_mono.eval_runtime({"idx": np.array([1, 2, 2, 5])}) is True
    assert g_strict.eval_runtime({"idx": np.array([1, 2, 2, 5])}) is False
    assert g_strict.eval_runtime({"idx": np.array([1, 2, 4, 5])}) is True
    assert g_mono.eval_runtime({"idx": np.array([1, 3, 2, 5])}) is False
    assert g_desc.eval_runtime({"idx": np.array([5, 3, 3, 1])}) is True
    assert g_mono.eval_runtime({"idx": np.array([1.0, np.nan, 2.0])}) is False


# }}}


# {{{ 2. Static Soundness Refusal with ISL Counterexamples


def test_unsound_specialization_refused_with_exact_isl_counterexamples() -> None:
    base = Schedule(_poly_affine_dot, target="c")

    # 1. Unjustified divisibility: guard n % 8 == 0, branch assumes n % 16 == 0
    with pytest.raises(UnsoundSpecialization) as exc_info:
        base.fast_path(
            Divisible("n", 8),
            lambda s: s.assume(_poly_affine_dot.n % 16 == 0).split(
                _poly_affine_dot.j, 16
            ),
            label="bad_div16",
        )
    exc = exc_info.value
    assert exc.kind == "assumption-unsound"
    assert exc.counterexample is not None
    assert exc.counterexample["n"] % 8 == 0
    assert exc.counterexample["n"] % 16 != 0

    # 2. Unjustified range assumption: guard 1 <= n <= 16, branch assumes n <= 8
    with pytest.raises(UnsoundSpecialization) as exc_rng:
        base.fast_path(
            RangeBound("n", lo=1, hi=16),
            lambda s: s.assume(_poly_affine_dot.n <= 8),
            label="bad_range",
        )
    assert exc_rng.value.kind == "assumption-unsound"
    assert exc_rng.value.counterexample is not None
    assert 9 <= exc_rng.value.counterexample["n"] <= 16

    # 3. Overlapping branches refused when require_disjoint=True
    with pytest.raises(UnsoundSpecialization) as exc_ov:
        base.fast_path(
            Divisible("n", 16),
            lambda s: s.split(_poly_affine_dot.j, 16),
            label="div16",
            require_disjoint=True,
        ).fast_path(
            Divisible("n", 8),
            lambda s: s.split(_poly_affine_dot.j, 8),
            label="div8",
            require_disjoint=True,
        )
    assert exc_ov.value.kind == "overlap"
    assert exc_ov.value.counterexample is not None

    # 4. Different kernel returned from transform refused cleanly
    with pytest.raises(UnsoundSpecialization) as exc_term:
        base.fast_path(Eq("n", 4), lambda _s: Schedule(_saxpy_1d, target="c"))
    assert exc_term.value.kind == "term-mismatch"

    # 5. Sound disjoint specialization records equivalence + disjointness facts
    good = (
        base.fast_path(
            Eq("n", 4),
            lambda s: s.unroll(_poly_affine_dot.j),
            label="n_eq4",
            require_disjoint=True,
        )
        .fast_path(
            Divisible("n", 8),
            lambda s: s.split(_poly_affine_dot.j, 8).unroll(_poly_affine_dot.j.inner),
            label="n_div8",
            require_disjoint=True,
        )
    )
    assert isinstance(good, DispatchSchedule)
    assert len(good.equivalence_facts) == 2
    assert good.disjoint_fact is not None
    assert good.disjoint_fact.status.value == "decided"
    assert all(f.status.value != "refuted" for f in good.facts())


# }}}


# {{{ 3. Branch-Hoisted Codegen (C, Wasm, OpenCL) + NativeCDispatch Parity


def test_branch_hoisted_emit_code_and_native_c_dispatch_parity() -> None:
    base = Schedule(_poly_affine_dot, target="c")
    disp = (
        fast_path(
            base,
            Eq("n", 4),
            lambda s: s.unroll(_poly_affine_dot.j),
            label="dim4",
        )
        .fast_path(
            Divisible("n", 8),
            lambda s: s.split(_poly_affine_dot.j, 8).unroll(_poly_affine_dot.j.inner),
            label="div8",
        )
    )

    # C codegen via both disp.emit_code() and top-level loopty.emit_code(disp)
    c_code = emit_code(disp, target="c")
    assert c_code == disp.emit_code(target="c")
    assert "if ((n == 4))" in c_code
    assert "if (((n % 8) == 0))" in c_code
    assert "_poly_affine_dot__fastpath_0_dim4" in c_code
    assert "_poly_affine_dot__fastpath_1_div8" in c_code
    assert "_poly_affine_dot__fallback" in c_code

    # Wasm and OpenCL codegen emit valid branch-hoisted dispatchers
    wasm_code = disp.emit_code(target="wasm")
    assert "if ((n == 4))" in wasm_code
    assert "_poly_affine_dot__fallback" in wasm_code

    cl_code = disp.emit_code(target="opencl")
    assert "__kernel void" in cl_code
    assert "_poly_affine_dot(" in cl_code
    assert "if ((n == 4))" in cl_code

    # Native zero-Python C dispatcher bit-for-bit parity across all paths
    native = disp.compile_c()
    assert isinstance(native, NativeCDispatch)
    rng = np.random.default_rng(99)
    for nv in (4, 8, 13, 16, 1):
        A = rng.integers(-20, 20, size=(32, nv), dtype=np.int64)
        x = rng.integers(-20, 20, size=(nv,), dtype=np.int64)
        y = np.zeros(32, dtype=np.int64)
        native(A=Arr.from_numpy(A), x=Arr.from_numpy(x), y=Arr.from_numpy(y))
        np.testing.assert_array_equal(y, A @ x)

    # Runtime-only Monotone guard compiles via .compiled('c') and dispatches accurately
    g_disp = Schedule(_gather_monotone, target="c").fast_path(
        All(Divisible("n", 8), Monotone("idx")),
        lambda s: s.split(_gather_monotone.out.i, 8).unroll(
            _gather_monotone.out.i.inner
        ),
        label="sorted_div8",
    )
    with pytest.raises(ValueError, match="C-expressible guards"):
        g_disp.compile_c()

    g_run = g_disp.compiled(target="c")
    tbl = np.arange(32, dtype=np.float32) * 0.5
    s_idx = np.arange(16, dtype=np.int64)
    r_idx = np.array([5, 1, 9, 2, 0, 7, 3, 4, 8, 6, 10, 11, 12, 13, 14, 15], np.int64)
    out1 = Arr.zeros((16,), np.float32)
    out2 = Arr.zeros((16,), np.float32)
    g_run(table=Arr.from_numpy(tbl), idx=Arr.from_numpy(s_idx), out=out1)
    assert g_run.last_branch == "sorted_div8"
    np.testing.assert_allclose(out1.numpy(), tbl[s_idx])
    g_run(table=Arr.from_numpy(tbl), idx=Arr.from_numpy(r_idx), out=out2)
    assert g_run.last_branch == "fallback"
    np.testing.assert_allclose(out2.numpy(), tbl[r_idx])


# }}}


# {{{ 4. Evolutionary Search Integration (legal_moves, mutate, crossover, evolve)


def test_evolutionary_operators_and_evolve_fast_paths_end_to_end() -> None:
    suite = WorkloadSuite(
        [
            WorkloadCase("dim4", {"m": 512, "n": 4}, weight=0.5, dtype="int64"),
            WorkloadCase("dim8", {"m": 512, "n": 8}, weight=0.3, dtype="int64"),
            WorkloadCase("dim13", {"m": 512, "n": 13}, weight=0.2, dtype="int64"),
        ]
    )
    base = Schedule(_poly_affine_dot, target="c")

    # legal_moves with suite proposes exact small-N Eq unroll + Divisible unroll moves
    moves = legal_moves(base, target="cpu", include_guarded=True, suite=suite)
    guarded = [m for m in moves if m.category == "guarded_specialization"]
    assert any(isinstance(m.guard, Eq) and m.guard.param == "n" for m in guarded)
    assert any(isinstance(m.guard, Divisible) and m.guard.param == "n" for m in guarded)

    # Verified mutation & crossover preserve buildability and 0 REFUTED
    import random

    rng = random.Random(42)
    m1 = mutate_dispatch(base, suite=suite, target="cpu", rng=rng)
    assert isinstance(m1, DispatchSchedule)
    assert m1.buildable[0]
    assert all(f.status.value != "refuted" for f in m1.facts())

    p_a = base.fast_path(
        Eq("n", 4), lambda s: s.unroll(_poly_affine_dot.j), label="eq4"
    )
    p_b = base.fast_path(
        Divisible("n", 8),
        lambda s: s.split(_poly_affine_dot.j, 8).unroll(_poly_affine_dot.j.inner),
        label="div8",
    )
    child = crossover_dispatch(p_a, p_b, rng=rng)
    assert isinstance(child, DispatchSchedule)
    assert len(child.branches) == 2
    # Specificity ordering places Eq("n", 4) before Divisible("n", 8)
    assert isinstance(child.branches[0].guard, Eq)
    assert isinstance(child.branches[1].guard, Divisible)
    assert all(f.status.value != "refuted" for f in child.facts())

    # Static roofline fitness scoring mode works cleanly
    rf_fit = score_dispatch_on_suite(child, suite, target="cpu", mode="roofline")
    assert isinstance(rf_fit, WorkloadFitness)
    assert rf_fit.zero_refuted is True
    assert rf_fit.weighted_score_us > 0.0
    assert rf_fit.per_case_branch == {
        "dim4": "eq4",
        "dim8": "div8",
        "dim13": "fallback",
    }

    # End-to-end measured CPU evolution with numpy reference
    def _np_ref(A, x, y):
        y.numpy()[:] = y.numpy() + A.numpy() @ x.numpy()
        return {"y": y}

    res = evolve_fast_paths(
        base,
        suite,
        generations=2,
        population_size=4,
        max_branches=3,
        target="cpu",
        mode="measured",
        repeats=5,
        warmup=2,
        seed=5,
        reference=_np_ref,
        use_native_c=True,
    )
    assert isinstance(res, EvolutionResult)
    assert res.best_fitness.parity_passed is True
    assert res.best_fitness.max_abs_error == 0.0
    assert res.proof_summary["refuted_facts"] == 0
    assert res.candidates_evaluated >= 2
    assert len(res.generation_history) == 3  # Gen 0, 1, 2
    assert res.best_dispatch.buildable[0]
    assert res.ledger.best_for("suite_weighted", metric="weighted_us") is not None


# }}}


# {{{ 5. Compiler-Side _isl_fastpaths Regressions (Direct DBM & Cached Witness)


def test_isl_fastpaths_direct_dbm_and_cached_refuted_witness(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(ENV_ISL_FASTPATHS, "1")
    reset_oracle_fastpath_stats(clear_cache=True)

    # Direct DBM subsumption without Floyd-Warshall
    win32 = isl.Set(
        "[b, h, n] -> { [bi, hi, i, j] : "
        "0 <= bi < b and 0 <= hi < h and 0 <= i < n and 0 <= j <= i and i - 32 < j }"
    )
    win64 = isl.Set(
        "[b, h, n] -> { [bi, hi, i, j] : "
        "0 <= bi < b and 0 <= hi < h and 0 <= i < n and 0 <= j <= i and i - 64 < j }"
    )
    assert bool(is_subset(win32, win64)) is True
    st1 = oracle_fastpath_stats()
    assert st1["tier2"] == 1 and st1["tier4_isl"] == 0

    # Refuted 6D separable subset caches witness on Tier 0 for repeat queries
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
    v1 = is_subset(ref_small, ref_large)
    assert bool(v1) is False and v1.witness is not None
    v2 = is_subset(ref_small.copy(), ref_large.copy())
    assert bool(v2) is False and v2.witness == v1.witness
    st2 = oracle_fastpath_stats()
    assert st2["tier0"] >= 1
    assert st2["tier4_isl"] == 0


# }}}
