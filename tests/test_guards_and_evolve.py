# ruff: noqa: F821
"""Comprehensive tests for checked specialization guards and agent-evolution primitives.

Covers:
1. Strict lazy-import boundary for ``loopty.schedule.guards``, ``loopty.perf.evolve``,
and
   new top-level ``loopty`` lazy exports (zero eager ``loopy``/``islpy``/
   ``pyopencl``/``lanky`` imports).
2. Typed guards (``Divisible``, ``RangeBound``, ``Eq``, ``StrideOne``, ``All``,
   ``Any``, ``Not``): runtime evaluation, C/OpenCL/CUDA expressions, Presburger
   ISL constraints, ``is_presburger`` classification, and ISL-verified
   ``covers_all`` / ``disjoint`` partition proofs under ``isl_quota``.
3. Live compiled ``DispatchSchedule`` execution via ``Schedule.specialize_when``
   (single-branch and chained Timsort-style multi-branch dispatch, ISL gist +
   parameter assumptions, ``lanky.ledger.Fact`` 100% coverage certificate,
   numerical parity, and per-branch ``dispatch_stats()`` hit counters).
4. ``diff_roofline`` / ``RooflineDelta`` structured comparison & summary.
5. ``legal_moves`` legality-checked move enumeration (including filtering out
   illegal casts on carried recurrences).
6. End-to-end MAP-Elites ``EvolutionLedger`` -> ``compile_dispatcher`` live
   execution across a mixed-shape ``WorkloadSuite`` + unseen fallback shapes,
   with parity rejection of incorrect candidates, Pareto-front queries, and
   verified dispatch routing.
7. Unified ``backend.py`` delegation to ``tcb_gate.verify_template_domain_contract``.
"""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from loopty import (
    Arr,
    Fin,
    Schedule,
    Scratch,
    Where,
    kernel,
    reduce_sum,
)
from loopty.math import exp
from loopty.perf.evolve import (
    EvolutionEntry,
    EvolutionLedger,
    RooflineDelta,
    WorkloadCase,
    WorkloadSuite,
    diff_roofline,
    legal_moves,
    verify_parity,
)
from loopty.schedule.guards import (
    All,
    Any,
    DispatchBranch,
    DispatchSchedule,
    Divisible,
    Eq,
    Not,
    RangeBound,
    StrideOne,
    covers_all,
    disjoint,
)
from loopty.verify.tcb_gate import UnsupportedTemplateLowering

# {{{ Test kernels


@kernel
def _vec_saxpy(
    a: Arr[Fin[n], np.float32],
    b: Arr[Fin[n], np.float32],
    alpha: np.float32,
    out: Arr[Fin[n], np.float32],
):
    for i in out.dom:
        out[i] = alpha * a[i] + b[i]


@kernel
def _gemm_small(
    a: Arr[Fin[m], Fin[k], np.float32],
    b: Arr[Fin[k], Fin[n], np.float32],
    c: Arr[Fin[m], Fin[n], np.float32],
):
    for i, j in c.dom:
        c[i, j] = reduce_sum(a[i, r] * b[r, j] for r in a.dom[i])


@kernel
def _recurrence_1d(
    a: Arr[Fin[n], np.float32],
    out: Arr[Fin[n], np.float32],
):
    for i in out.dom:
        out[i] = a[i] + (out[i - 1] if i > 0 else np.float32(0.0))


# }}}


# {{{ 1. Lazy import boundary


def test_guards_evolve_and_top_level_lazy_exports() -> None:
    """Importing guards, evolve, and specialized submodules loads zero heavy deps."""
    probe = """import sys
import loopty
import loopty.schedule.guards
import loopty.perf.evolve

from loopty.schedule.guards import (
    Guard,
    Divisible,
    RangeBound,
    Eq,
    StrideOne,
    All,
    Any,
    Not,
    covers_all,
    disjoint,
    DispatchBranch,
    DispatchSchedule,
    CompiledDispatch,
    specialize_when,
)
from loopty.perf.evolve import (
    WorkloadCase,
    WorkloadSuite,
    RooflineDelta,
    diff_roofline,
    LegalMove,
    legal_moves,
    ParityCheck,
    verify_parity,
    EvolutionEntry,
    EvolutionLedger,
)
from loopty.verify.tcb_gate import (
    DomainContractCertificate,
    UnsupportedTemplateLowering,
    verify_template_domain_contract,
)
from loopty.pipeline.out_of_core import (
    ChunkSpec,
    ChunkPartition,
    OutOfCoreStream,
    VRAMBudgetExceeded,
    partition_chunks,
    stream_out_of_core,
    verify_partition,
)
from loopty.verify.precision import (
    PrecisionSpec,
    PrecisionPlan,
    recommend_precision,
    trace_precision,
)

assert Any is loopty.schedule.guards.Any
assert issubclass(Any, Guard)

bad = [m for m in ("loopy", "islpy", "pyopencl", "lanky") if m in sys.modules]
assert not bad, f"eager heavy imports detected: {bad}"
"""
    subprocess.run([sys.executable, "-c", probe], check=True)


# }}}


# {{{ 2. Guard predicates, C/ISL lowering, and partition proofs


def test_guard_runtime_c_expr_and_isl_constraints() -> None:
    g_div = Divisible("n", 8)
    g_rng = RangeBound("n", lo=16, hi=128)
    g_eq = Eq("k", 32)
    g_stride = StrideOne("a", axis=-1)

    assert g_div.is_presburger is True
    assert g_rng.is_presburger is True
    assert g_eq.is_presburger is True
    assert g_stride.is_presburger is False

    # Runtime evaluation
    assert g_div.eval_runtime({"n": 16}) is True
    assert g_div.eval_runtime({"n": 13}) is False
    assert g_div.eval_runtime({}) is False

    assert g_rng.eval_runtime({"n": 16}) is True
    assert g_rng.eval_runtime({"n": 128}) is True
    assert g_rng.eval_runtime({"n": 15}) is False
    assert g_rng.eval_runtime({"n": 129}) is False

    assert g_eq.eval_runtime({"k": 32}) is True
    assert g_eq.eval_runtime({"k": 16}) is False

    c_contig = np.zeros((4, 8), dtype=np.float32)
    non_contig = c_contig[:, ::2]
    f_contig = np.asfortranarray(c_contig)
    assert g_stride.eval_runtime({"a": c_contig}) is True
    assert g_stride.eval_runtime({"a": Arr.from_numpy(c_contig)}) is True
    assert g_stride.eval_runtime({"a": non_contig}) is False
    assert g_stride.eval_runtime({"a": f_contig}) is False
    assert StrideOne("a", axis=0).eval_runtime({"a": f_contig}) is True
    assert g_stride.eval_runtime({}) is False

    # C expressions
    assert g_div.to_c_expr() == "((n % 8) == 0)"
    assert g_rng.to_c_expr() == "((n >= 16) && (n <= 128))"
    assert g_eq.to_c_expr() == "(k == 32)"
    assert g_stride.to_c_expr() is None

    # ISL constraints
    assert g_div.to_isl_constraints(["n"]) == "(n mod 8 = 0)"
    assert g_rng.to_isl_constraints(["n"]) == "(n >= 16 and n <= 128)"
    assert g_eq.to_isl_constraints(["k"]) == "(k = 32)"
    assert g_stride.to_isl_constraints(["n"]) is None

    with pytest.raises(ValueError, match="not present in params"):
        g_div.to_isl_constraints(["m"])

    # Composition: All / Any / Not and operator sugar
    comp = Any(g_div & g_rng, g_eq)
    assert comp == ((g_div & g_rng) | g_eq)
    assert comp.is_presburger is True
    assert comp.eval_runtime({"n": 24, "k": 1}) is True
    assert comp.eval_runtime({"n": 13, "k": 32}) is True
    assert comp.eval_runtime({"n": 13, "k": 1}) is False
    assert comp.to_c_expr() is not None
    assert comp.to_isl_constraints(["n", "k"]) is not None

    neg = ~g_div
    assert isinstance(neg, Not)
    assert neg.eval_runtime({"n": 13}) is True
    assert neg.eval_runtime({"n": 16}) is False
    assert neg.to_c_expr() == "(!(((n % 8) == 0)))"
    assert neg.to_isl_constraints(["n"]) == "(not (n mod 8 = 0))"

    mixed = All(g_div, g_stride)
    assert mixed.is_presburger is False
    assert mixed.to_c_expr() is None
    assert mixed.to_isl_constraints(["n"]) is None
    assert mixed.eval_runtime({"n": 16, "a": c_contig}) is True
    assert mixed.eval_runtime({"n": 16, "a": non_contig}) is False


def test_isl_covers_all_and_disjoint_proofs() -> None:
    # Exact complementary partition: n % 8 == 0 and ~(n % 8 == 0)
    g8 = Divisible("n", 8)
    ng8 = Not(g8)
    assert covers_all([g8, ng8], ["n"]) is True
    assert disjoint(g8, ng8, ["n"]) is True

    # Range partition over non-negative sizes n >= 0
    small = RangeBound("n", lo=0, hi=15)
    med = RangeBound("n", lo=16, hi=63)
    large = RangeBound("n", lo=64)
    assert covers_all([small, med, large], ["n"]) is True
    assert disjoint(small, med, ["n"]) is True
    assert disjoint(med, large, ["n"]) is True
    assert disjoint(small, large, ["n"]) is True

    # Gap in partition detected by ISL
    gapped_large = RangeBound("n", lo=65)
    assert covers_all([small, med, gapped_large], ["n"]) is False

    # Overlapping ranges detected by ISL
    overlap = RangeBound("n", lo=10, hi=20)
    assert disjoint(small, overlap, ["n"]) is False

    # Divisible(n, 16) and Divisible(n, 8) overlap (e.g. n = 16)
    g16 = Divisible("n", 16)
    assert disjoint(g16, g8, ["n"]) is False
    assert disjoint(g16, All(g8, Not(g16)), ["n"]) is True

    # Soundness with non-Presburger runtime predicate:
    # StrideOne cannot statically cover anything, but All(g8, StrideOne) is
    # still guaranteed disjoint from Not(g8).
    s_fast = All(g8, StrideOne("a"))
    assert covers_all([s_fast, ng8], ["n"]) is False
    assert disjoint(s_fast, ng8, ["n"]) is True


# }}}


# {{{ 3. Live compiled DispatchSchedule via Schedule.specialize_when


def test_specialize_when_live_dispatch_parity_and_stats() -> None:
    """Divisible('n', 8) fast vectorized/tiled branch + general fallback."""
    base = Schedule(_vec_saxpy, target="c")
    disp = base.specialize_when(
        Divisible("n", 8),
        lambda s: s.split(_vec_saxpy.out.i, 8).simd(_vec_saxpy.out.i.inner),
        label="div8_simd",
    )
    assert isinstance(disp, DispatchSchedule)
    assert all(isinstance(b, DispatchBranch) for b in disp.branches)
    assert disp.buildable[0], disp.buildable[1]
    assert disp.coverage_fact.status.value == "decided"
    assert disp.coverage_fact.decided_by == "isl"
    assert len(disp.branch_facts) == 1
    assert disp.branch_facts[0].provenance["applied_assumptions"] == ("n % 8 == 0",)
    assert all(f.status.value != "refuted" for f in disp.facts())

    runner = disp.compiled(target="c")
    general = base.compiled()
    rng = np.random.default_rng(42)
    alpha = np.float32(2.25)

    for n in (13, 16, 25, 32):
        a_np = rng.uniform(-2.0, 2.0, size=n).astype(np.float32)
        b_np = rng.uniform(-2.0, 2.0, size=n).astype(np.float32)
        out_disp = Arr.zeros((n,), np.float32)
        out_gen = Arr.zeros((n,), np.float32)

        runner(
            a=Arr.from_numpy(a_np),
            b=Arr.from_numpy(b_np),
            alpha=alpha,
            out=out_disp,
        )
        general(
            a=Arr.from_numpy(a_np),
            b=Arr.from_numpy(b_np),
            alpha=alpha,
            out=out_gen,
        )
        expected_branch = "div8_simd" if n % 8 == 0 else "fallback"
        assert runner.last_branch == expected_branch
        np.testing.assert_allclose(
            out_disp.numpy(), out_gen.numpy(), rtol=1e-6, atol=1e-6
        )
        np.testing.assert_allclose(
            out_disp.numpy(), alpha * a_np + b_np, rtol=1e-5, atol=1e-5
        )

    stats = runner.dispatch_stats()
    assert stats == {"div8_simd": 2, "fallback": 2}


def test_specialize_when_chained_timsort_branches() -> None:
    """Chained specialize_when routes div16 -> div8 -> fallback in priority order."""
    base = Schedule(_vec_saxpy, target="c")
    disp = base.specialize_when(
        Divisible("n", 16),
        lambda s: s.split(_vec_saxpy.out.i, 16).simd(_vec_saxpy.out.i.inner),
        label="div16",
    ).specialize_when(
        Divisible("n", 8),
        lambda s: s.split(_vec_saxpy.out.i, 8).simd(_vec_saxpy.out.i.inner),
        label="div8",
    )
    assert len(disp.branches) == 2
    assert disp.coverage_fact.status.value == "decided"
    assert disp.coverage_fact.decided_by == "isl"

    runner = disp.compiled(target="c")
    rng = np.random.default_rng(7)
    alpha = np.float32(0.75)

    for n, expected in (
        (32, "div16"),
        (24, "div8"),
        (16, "div16"),
        (13, "fallback"),
        (8, "div8"),
    ):
        a_np = rng.uniform(-1.0, 1.0, size=n).astype(np.float32)
        b_np = rng.uniform(-1.0, 1.0, size=n).astype(np.float32)
        out = Arr.zeros((n,), np.float32)
        runner(a=Arr.from_numpy(a_np), b=Arr.from_numpy(b_np), alpha=alpha, out=out)
        assert runner.last_branch == expected
        np.testing.assert_allclose(
            out.numpy(), alpha * a_np + b_np, rtol=1e-5, atol=1e-5
        )

    assert runner.dispatch_stats() == {"div16": 2, "div8": 2, "fallback": 1}


def test_specialize_when_with_runtime_stride_guard() -> None:
    """Non-Presburger StrideOne guard dispatches safely with structural totality."""
    base = Schedule(_vec_saxpy, target="c")
    disp = base.specialize_when(
        All(Divisible("n", 8), StrideOne("a")),
        lambda s: s.split(_vec_saxpy.out.i, 8).simd(_vec_saxpy.out.i.inner),
        label="contig_div8",
    )
    assert disp.coverage_fact.status.value == "decided"
    assert disp.coverage_fact.decided_by == "structural-totality"

    runner = disp.compiled(target="c")
    a_full = np.arange(32, dtype=np.float32)
    b_np = np.ones(16, dtype=np.float32)
    alpha = np.float32(2.0)

    # Contiguous n=16 hits fast path
    out_fast = Arr.zeros((16,), np.float32)
    runner(
        a=Arr.from_numpy(np.ascontiguousarray(a_full[:16])),
        b=Arr.from_numpy(b_np),
        alpha=alpha,
        out=out_fast,
    )
    assert runner.last_branch == "contig_div8"

    # Non-contiguous slice (n=16, stride=2 elements) is routed to fallback by guard
    sel_label, _sel_fn = runner.select_branch(
        {"a": a_full[::2], "b": b_np, "alpha": alpha, "out": np.zeros(16, np.float32)}
    )
    assert sel_label == "fallback"

    # Non-divisible contiguous input (n=13) executes on general fallback with parity
    a_13 = np.ascontiguousarray(a_full[:13])
    b_13 = np.ones(13, dtype=np.float32)
    out_slow = Arr.zeros((13,), np.float32)
    runner(
        a=Arr.from_numpy(a_13),
        b=Arr.from_numpy(b_13),
        alpha=alpha,
        out=out_slow,
    )
    assert runner.last_branch == "fallback"
    np.testing.assert_allclose(
        out_slow.numpy(), alpha * a_13 + b_13, rtol=1e-5, atol=1e-5
    )
    assert runner.dispatch_stats() == {"contig_div8": 1, "fallback": 1}


# }}}


# {{{ 4. diff_roofline & RooflineDelta


def test_diff_roofline_structured_deltas_and_summary() -> None:
    s_base = Schedule(_gemm_small, target="c")
    s_opt = (
        Schedule(_gemm_small, target="c")
        .tile(_gemm_small.c.i, _gemm_small.c.j, 16, 16)
        .simd(_gemm_small.c.j.inner)
    )
    delta = diff_roofline(
        s_base,
        s_opt,
        target="cpu",
        shapes={"m": 128, "n": 128, "k": 128},
    )
    assert isinstance(delta, RooflineDelta)
    assert delta.flops_a == pytest.approx(delta.flops_b)
    assert delta.flops_delta == pytest.approx(0.0)
    assert delta.bytes_a > 0.0 and delta.bytes_b > 0.0
    assert delta.ai_a > 0.0 and delta.ai_b > 0.0
    assert isinstance(delta.bottleneck_transition, str) and delta.bottleneck_transition
    assert isinstance(delta.est_regs_delta, int)
    assert isinstance(delta.local_bytes_delta, int)
    assert isinstance(delta.private_bytes_delta, int)
    assert isinstance(delta.spill_risk_delta, str)
    assert isinstance(delta.warning_delta, int)

    txt = delta.summary()
    assert "RooflineDelta" in txt
    assert "FLOPs:" in txt
    assert "Bottleneck:" in txt
    assert "Spill risk:" in txt
    assert "Warnings:" in txt


# }}}


# {{{ 5. legal_moves legality-checked enumeration


def test_legal_moves_enumerates_valid_and_filters_illegal() -> None:
    # 1. Parallelizable 1D kernel yields tiling, vectorization, unrolling,
    #    parallelism, and guarded_specialization moves — all legal!
    s_vec = Schedule(_vec_saxpy, target="c")
    moves = legal_moves(s_vec, target="cpu", include_guarded=True)
    categories = {m.category for m in moves}
    assert {
        "tiling",
        "vectorization",
        "unrolling",
        "parallelism",
        "guarded_specialization",
    } <= categories

    # Every returned move must apply cleanly without raising and stay valid.
    for mv in moves:
        res = mv.apply_fn(s_vec)
        assert res.buildable[0], (
            f"{mv.name} produced unbuildable schedule: {res.buildable[1]}"
        )
        assert all(f.status.value != "refuted" for f in res.facts()), mv.name

    # Without guarded moves
    unguarded = legal_moves(s_vec, target="cpu", include_guarded=False)
    assert all(m.category != "guarded_specialization" for m in unguarded)

    # 2. Carried recurrence: illegal parallelization / SIMD MUST be filtered out!
    s_rec = Schedule(_recurrence_1d, target="c")
    rec_moves = legal_moves(s_rec, target="cpu", include_guarded=False)
    assert all(m.category != "parallelism" for m in rec_moves)
    for mv in rec_moves:
        res = mv.apply_fn(s_rec)
        assert res.buildable[0]
        assert all(f.status.value != "refuted" for f in res.facts())


# }}}


# {{{ 6. End-to-end EvolutionLedger -> compile_dispatcher


def test_evolution_ledger_end_to_end_compile_dispatcher() -> None:
    suite = WorkloadSuite(
        [
            WorkloadCase("small_odd", {"n": 13}, weight=1.0),
            WorkloadCase("medium_div8", {"n": 24}, weight=2.0),
            WorkloadCase("large_div16", {"n": 64}, weight=3.0),
        ]
    )
    assert len(suite) == 3
    assert suite.total_weight == pytest.approx(6.0)
    assert suite["medium_div8"].shapes == {"n": 24}
    assert suite.weighted_score(
        {"small_odd": 1.0, "medium_div8": 2.0, "large_div16": 3.0}
    ) == pytest.approx((1.0 + 4.0 + 9.0) / 6.0)

    base = Schedule(_vec_saxpy, target="c")
    sched_div16 = (
        base.assume(_vec_saxpy.n % 16 == 0)
        .split(_vec_saxpy.out.i, 16)
        .simd(_vec_saxpy.out.i.inner)
    )
    sched_div8 = (
        base.assume(_vec_saxpy.n % 8 == 0)
        .split(_vec_saxpy.out.i, 8)
        .simd(_vec_saxpy.out.i.inner)
    )
    sched_unroll = base.unroll(_vec_saxpy.out.i, 2)

    # verify_parity catches a broken candidate
    def _wrong_runner(**kwargs):
        kwargs["out"].numpy()[:] = -999.0
        return {"out": kwargs["out"]}

    bad_chk = verify_parity(_wrong_runner, _vec_saxpy, suite["small_odd"])
    assert not bad_chk
    assert bad_chk.max_abs_error > 1.0

    ledger = EvolutionLedger(default_metric="latency_ms")

    # Wrong candidate rejected when verify_inputs is provided
    rejected = ledger.record(
        "small_odd",
        _wrong_runner,
        score=0.001,
        verify_against=_vec_saxpy,
        verify_inputs=suite["small_odd"],
    )
    assert rejected is None

    # Record verified elites per regime (with secondary metrics for Pareto front)
    e1 = ledger.record(
        "large_div16",
        sched_div16,
        score=0.12,
        guard=Divisible("n", 16),
        label="div16_simd",
        metrics={"latency_ms": 0.12, "roofline_fraction": 0.72},
        verify_against=_vec_saxpy,
        verify_inputs=suite["large_div16"],
    )
    assert isinstance(e1, EvolutionEntry)
    assert e1.parity_verified is True
    assert e1.max_abs_error is not None and e1.max_abs_error < 1e-5

    # Worse candidate in the same cell does not overwrite elite
    ledger.record(
        "large_div16",
        base,
        score=0.50,
        label="baseline_slow",
        metrics={"latency_ms": 0.50, "roofline_fraction": 0.25},
        verify_against=_vec_saxpy,
        verify_inputs=suite["large_div16"],
    )
    assert ledger.best_for(suite["large_div16"]).label == "div16_simd"

    ledger.record(
        "medium_div8",
        sched_div8,
        score=0.18,
        guard=Divisible("n", 8),
        label="div8_simd",
        metrics={"latency_ms": 0.18, "roofline_fraction": 0.61},
        verify_against=_vec_saxpy,
        verify_inputs=suite["medium_div8"],
    )
    ledger.record(
        "small_odd",
        sched_unroll,
        score=0.09,
        guard=RangeBound("n", lo=1, hi=15),
        label="small_unroll",
        metrics={"latency_ms": 0.09, "roofline_fraction": 0.40},
        verify_against=_vec_saxpy,
        verify_inputs=suite["small_odd"],
    )

    # Pareto front across (latency_ms↓, roofline_fraction↑) keeps non-dominated cells
    front = ledger.pareto_front(
        objectives=[("latency_ms", False), ("roofline_fraction", True)]
    )
    front_labels = {e.label for e in front}
    assert {"small_unroll", "div16_simd"} <= front_labels

    # Synthesize verified DispatchSchedule from ledger + suite
    disp = ledger.compile_dispatcher(suite, base, name="saxpy_evolved")
    assert isinstance(disp, DispatchSchedule)
    assert all(isinstance(b, DispatchBranch) for b in disp.branches)
    assert disp.buildable[0], disp.buildable[1]
    assert disp.coverage_fact.status.value == "decided"
    assert disp.coverage_fact.decided_by == "isl"

    # Run live across all suite shapes plus unseen n=19 (guaranteed fallback)
    runner = disp.compiled(target="c")
    expected_routes = [
        (WorkloadCase("c64", {"n": 64}), "div16_simd"),
        (WorkloadCase("c24", {"n": 24}), "div8_simd"),
        (WorkloadCase("c13", {"n": 13}), "small_unroll"),
        (WorkloadCase("unseen_19", {"n": 19}), "fallback"),
    ]
    for case, expected_branch in expected_routes:
        inputs = case.make_inputs(_vec_saxpy, seed=case.shapes["n"])
        ref_inputs = case.make_inputs(_vec_saxpy, seed=case.shapes["n"])
        runner(**inputs)
        _vec_saxpy(**ref_inputs)
        assert runner.last_branch == expected_branch
        np.testing.assert_allclose(
            inputs["out"].numpy(),
            ref_inputs["out"].numpy(),
            rtol=1e-5,
            atol=1e-5,
        )

    assert runner.dispatch_stats() == {
        "div16_simd": 1,
        "div8_simd": 1,
        "small_unroll": 1,
        "fallback": 1,
    }


# }}}


# {{{ 7. Unified backend.py -> tcb_gate delegation


def test_backend_fused_wmma_delegates_to_tcb_gate() -> None:
    """lower_cuda_fused_wmma_stages raises UnsupportedTemplateLowering via tcb_gate."""
    from loopty.backends.backend import lower_cuda_fused_wmma_stages

    @kernel
    def _odd_mask_attn(
        q: Arr[Fin[nb], Fin[2 * nkv], Fin[n], Fin[d], np.float32],
        k: Arr[Fin[nb], Fin[nkv], Fin[n], Fin[d], np.float32],
        v: Arr[Fin[nb], Fin[nkv], Fin[n], Fin[d], np.float32],
        sink: Arr[Fin[2 * nkv], np.float32],
        scale: np.float32,
        s: Scratch[
            Where[
                b : Fin[nb],
                h : Fin[2 * nkv],
                i : Fin[n],
                j : Fin[n],
                j % 2 == 1,
            ],
            np.float32,
        ],
        o: Arr[Fin[nb], Fin[2 * nkv], Fin[n], Fin[d], np.float32],
    ):
        for b, h, i, j in s.dom:
            s[b, h, i, j] = scale * reduce_sum(
                q[b, h, i, e] * k[b, h // 2, j, e] for e in q.dom[b, h, i]
            )
        for b, h, i, e in o.dom:
            o[b, h, i, e] = reduce_sum(
                exp(s[b, h, i, j]) * v[b, h // 2, j, e] for j in s.dom[b, h, i]
            ) / (exp(sink[h]) + reduce_sum(exp(s[b, h, i, j]) for j in s.dom[b, h, i]))

    with pytest.raises(
        UnsupportedTemplateLowering, match="refusing unsupported score domain"
    ) as exc_info:
        lower_cuda_fused_wmma_stages(
            Schedule(_odd_mask_attn, target="cuda:sm_90a"), head_dim=64
        )
    assert exc_info.value.template_name == "cuda_fused_wmma_stages"


# }}}
