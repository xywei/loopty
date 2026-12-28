# SPDX-License-Identifier: MIT
"""Tests for the Tiered RSI Micro-Optimizer Loop (Phase 3C, RFC #971).

Covers:
- Tier 0: ``TermArena`` hash-consing deduplication, ``TargetCaps``-aware cost
  model, and Pareto top-K pruning.
- Tier 1: Direct zero-``loopy`` ``lower_term_to_lir()``, ``verify_lir()``,
  ``validate_target_compatibility()``, and ``(structural_hash, target)`` cache.
- Tier 2: Zero-``loopy`` ``emit_c()`` + host ``cc -O2`` numerical parity
  (``< 1e-13``), parity rejection of buggy candidates, and micro-benchmarking.
- Tier 3: Proof-carrying receipts via ``lanky.egraph.EquivalenceProof`` +
  ``verify_proof_with_lanky`` when available, plus graceful fallback on older
  ``lanky`` releases without ``lanky.egraph``.
- Strict import isolation: ``import loopty.perf.rsi_loop`` imports zero
  ``loopy`` and zero ``islpy``, and full 4-tier optimization over ``Term``
  imports zero ``loopy``.
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

import islpy as isl
import lanky.terms as lt
import numpy as np
import pytest
from lanky.prelude import Real

from loopty.backends.protocol import (
    C_CAPS,
    CUDA_CAPS,
    WASM_CAPS,
    BackendRegistry,
    TargetCaps,
)
from loopty.ir.arena import TermArena
from loopty.ir.term import Access, ArrType, Stmt, Term
from loopty.perf import rsi_loop
from loopty.perf.rsi_loop import (
    FallbackEquivalenceProof,
    RSICandidate,
    RSICostModel,
    RSIReport,
    TieredRSIOptimizer,
    has_lanky_egraph,
    structural_hash_arena,
)

REPO_SRC = Path(__file__).resolve().parents[1] / "src"


def _make_poly3_term(*, use_pow: bool = True) -> Term:
    """Build ``y[i] = a*x[i]^3 + b*x[i]^2 + c*x[i] + d`` directly as a ``Term``."""
    i = lt.Var("i")
    xi = lt.Subscript(lt.Var("x"), i)
    a, b, c, d = lt.Var("a"), lt.Var("b"), lt.Var("c"), lt.Var("d")
    if use_pow:
        expr = a * (xi**3) + b * (xi**2) + c * xi + d
    else:
        expr = a * xi * xi * xi + b * xi * xi + c * xi + d
    return Term(
        name="poly3_eval",
        params=(
            ("x", ArrType((lt.Var("n"),), Real, (False,))),
            ("y", ArrType((lt.Var("n"),), Real, (False,))),
            ("a", Real),
            ("b", Real),
            ("c", Real),
            ("d", Real),
        ),
        sizes=("n",),
        stmts=(
            Stmt(
                id="S0",
                inames=("i",),
                domain=isl.Set("[n] -> { [i] : 0 <= i < n }"),
                assignee=Access("y", (i,)),
                expr=expr,
                kind="assign",
                guard=None,
                where="test",
                order=(0, 0),
            ),
        ),
        post=None,
    )


def _make_stencil_1d_term() -> Term:
    """Build a 1D 3-point stencil ``y[i] = 0.25*x[i-1] + 0.5*x[i] + 0.25*x[i+1]``."""
    i = lt.Var("i")
    x = lt.Var("x")
    interior = (
        0.25 * lt.Subscript(x, i - 1)
        + 0.5 * lt.Subscript(x, i)
        + 0.25 * lt.Subscript(x, i + 1)
    )
    return Term(
        name="stencil_1d",
        params=(
            ("x", ArrType((lt.Var("n"),), Real, (False,))),
            ("y", ArrType((lt.Var("n"),), Real, (False,))),
        ),
        sizes=("n",),
        stmts=(
            Stmt(
                id="S0",
                inames=("i",),
                domain=isl.Set("[n] -> { [i] : 1 <= i < n - 1 }"),
                assignee=Access("y", (i,)),
                expr=interior,
                kind="assign",
                guard=None,
                where="test",
                order=(0, 0),
            ),
            Stmt(
                id="S1",
                inames=("i",),
                domain=isl.Set("[n] -> { [i] : i = 0 and n > 0 }"),
                assignee=Access("y", (i,)),
                expr=lt.Subscript(x, i),
                kind="assign",
                guard=None,
                where="test",
                order=(1, 0),
            ),
            Stmt(
                id="S2",
                inames=("i",),
                domain=isl.Set("[n] -> { [i] : i = n - 1 and n > 1 }"),
                assignee=Access("y", (i,)),
                expr=lt.Subscript(x, i),
                kind="assign",
                guard=None,
                where="test",
                order=(2, 0),
            ),
        ),
        post=None,
    )


# ===========================================================================
# 1. Tier 0: TargetCaps Cost Model, Structural Hashing, Deduplication & Pruning
# ===========================================================================


class TestTier0ArenaAndCostModel:
    def test_target_caps_aware_cost_models(self) -> None:
        cpu_model = RSICostModel.for_target_caps(C_CAPS)
        gpu_model = RSICostModel.for_target_caps(CUDA_CAPS)
        wasm_relaxed = RSICostModel.for_target_caps(WASM_CAPS)
        wasm_strict_caps = TargetCaps(
            name="wasm-strict",
            kind="wasm",
            host_callable=False,
            requires_queue=False,
            address_spaces=frozenset({"global", "private"}),
            supports_shared_mem=False,
            supports_subgroups=False,
            supports_simd=True,
            simd_widths=(2, 4),
            supports_relaxed_simd=False,
            supports_fp64=True,
            supports_fp16=False,
            supports_bf16=False,
            supports_tensor_cores=False,
            supports_openmp=False,
            supports_mpi=False,
            c_flags_applicable=False,
            needs_constant_local_bounds=False,
        )
        wasm_strict = RSICostModel.for_target_caps(wasm_strict_caps)

        assert cpu_model.fma_supported is True
        assert gpu_model.fma_weight < cpu_model.fma_weight
        assert gpu_model.pow_weight > cpu_model.pow_weight
        assert wasm_relaxed.fma_supported is True
        assert wasm_strict.fma_supported is False
        assert wasm_strict.fma_weight > wasm_relaxed.fma_weight

    def test_structural_hash_is_insertion_order_and_commutativity_invariant(
        self,
    ) -> None:
        a1 = TermArena()
        e1 = a1.add(a1.mul(a1.var("a"), a1.var("x")), a1.var("b"))

        a2 = TermArena()
        _noise = a2.var("unused_z")
        e2 = a2.add(a2.var("b"), a2.mul(a2.var("x"), a2.var("a")))

        assert structural_hash_arena(a1, e1) == structural_hash_arena(a2, e2)
        assert structural_hash_arena(
            a1, e1, context_tag="k1"
        ) != structural_hash_arena(a2, e2, context_tag="k2")

    def test_tier0_pruning_respects_top_k_budget(self) -> None:
        poly_term = _make_poly3_term(use_pow=True)
        opt = TieredRSIOptimizer(target="c", top_k=3, use_egraph=False)
        report = opt.optimize(poly_term, run_tier2=False, run_tier3=False)

        assert report.total_candidates_explored > report.unique_arena_candidates
        assert report.deduplicated_at_tier0 > 0
        assert report.pruned_at_tier0 > 0
        assert len(report.candidates) <= 3
        assert report.cost_reduction_ratio >= 0.30


# ===========================================================================
# 2. End-to-End 4-Tier Polynomial Optimization
# ===========================================================================


class TestPolynomialRSIOptimization:
    def test_poly3_pow_end_to_end_four_tiers(self) -> None:
        poly_term = _make_poly3_term(use_pow=True)
        opt = TieredRSIOptimizer(target="c", top_k=8)

        rng = np.random.default_rng(7)
        x_in = rng.uniform(-1.5, 1.5, size=1024).astype(np.float64)
        inputs = {"x": x_in, "a": 1.25, "b": -0.75, "c": 0.5, "d": -2.0}

        report = opt.optimize(poly_term, inputs=inputs)

        assert isinstance(report, RSIReport)
        assert isinstance(report.winner, RSICandidate)
        # Tier 0: deduplication & >= 30% cost and mul reduction.
        assert report.deduplicated_at_tier0 > 0
        assert report.cost_reduction_ratio >= 0.30
        assert report.mul_reduction_ratio >= 0.30
        assert report.winner.tier0_cost < report.baseline.tier0_cost
        # Tier 1: lowering & verification succeeded.
        assert report.tier1_passed >= 2
        assert report.tier1_failed == 0
        assert report.winner.lir_kernel is not None
        # Tier 2: compiled C99 numerical parity < 1e-13 & speedup over pow().
        assert report.tier2_verified >= 2
        assert report.tier2_failed == 0
        assert report.winner.compiled_parity_err is not None
        assert report.winner.compiled_parity_err < 1e-13
        assert report.winner.median_us is not None and report.winner.median_us > 0.0
        assert report.baseline.median_us is not None
        assert report.speedup is not None and report.speedup > 1.0
        # Tier 3: proof attached & verified.
        assert report.tier3_proof_attached is True
        assert report.tier3_proof_verified is True
        assert report.winner.proof_certificate is not None

        if has_lanky_egraph():
            from lanky.egraph import EquivalenceProof, verify_proof_with_lanky

            assert report.used_egraph is True
            assert isinstance(report.winner.proof_certificate, EquivalenceProof)
            recheck = verify_proof_with_lanky(
                report.winner.proof_certificate, check_each_step=True
            )
            assert recheck.verified is True

    def test_poly3_expanded_mul_reduces_multiplications_and_cost(self) -> None:
        poly_mul = _make_poly3_term(use_pow=False)
        opt = TieredRSIOptimizer(target="c", top_k=8, selection_policy="cost")
        report = opt.optimize(poly_mul, sample_size=1024)

        assert report.deduplicated_at_tier0 > 0
        assert report.baseline.mul_count == 6
        assert report.winner.mul_count <= 3
        assert report.mul_reduction_ratio >= 0.50
        assert report.cost_reduction_ratio >= 0.30
        assert report.winner.compiled_parity_err is not None
        assert report.winner.compiled_parity_err < 1e-13
        assert report.tier3_proof_verified is True

    def test_bare_polynomial_expression_end_to_end(self) -> None:
        a, b, c, d, x = (
            lt.Var("a"),
            lt.Var("b"),
            lt.Var("c"),
            lt.Var("d"),
            lt.Var("x"),
        )
        expr = a * x**3 + b * x**2 + c * x + d
        opt = TieredRSIOptimizer(target="c", top_k=6)
        report = opt.optimize(expr, sample_size=512)

        assert report.cost_reduction_ratio >= 0.30
        assert report.winner.compiled_parity_err is not None
        assert report.winner.compiled_parity_err < 1e-13
        assert report.tier3_proof_verified is True

    def test_tier1_structural_cache_hits_on_repeated_rounds(self) -> None:
        poly_term = _make_poly3_term(use_pow=True)
        opt = TieredRSIOptimizer(target="c", top_k=6, selection_policy="cost")

        r1 = opt.optimize(poly_term, sample_size=512)
        assert r1.tier1_cache_hits == 0
        assert r1.tier1_cache_misses == len(r1.candidates)
        assert len(opt.tier1_cache) == r1.tier1_cache_misses

        # Second RSI round hits Tier 1 structural cache for every candidate.
        r2 = opt.optimize(poly_term, sample_size=512)
        assert r2.tier1_cache_hits > 0
        assert r2.tier1_cache_hits == len(r2.candidates)
        assert r2.tier1_cache_misses == 0
        assert {c.structural_hash for c in r2.candidates} == {
            c.structural_hash for c in r1.candidates
        }
        assert r2.winner.structural_hash == r1.winner.structural_hash

        # Clearing cache resets hits cleanly.
        opt.clear_cache()
        assert len(opt.tier1_cache) == 0


# ===========================================================================
# 3. End-to-End 4-Tier 1D Stencil Optimization & Parity Rejection Gate
# ===========================================================================


class TestStencilAndGates:
    def test_stencil_1d_end_to_end_four_tiers(self) -> None:
        stencil = _make_stencil_1d_term()
        opt = TieredRSIOptimizer(target="c", top_k=8, selection_policy="cost")

        rng = np.random.default_rng(19)
        x_in = rng.standard_normal(1024).astype(np.float64)
        report = opt.optimize(stencil, inputs={"x": x_in})

        assert report.deduplicated_at_tier0 > 0
        # 3 muls -> 1 mul (66.7% mul drop) and >= 30% Tier 0 cost reduction.
        assert report.baseline.mul_count == 3
        assert report.winner.mul_count <= 2
        assert report.mul_reduction_ratio >= 0.30
        assert report.cost_reduction_ratio >= 0.30
        assert report.winner.compiled_parity_err is not None
        assert report.winner.compiled_parity_err < 1e-13
        assert report.tier3_proof_verified is True

        if has_lanky_egraph():
            from lanky.egraph import EquivalenceProof, verify_proof_with_lanky

            assert isinstance(report.winner.proof_certificate, EquivalenceProof)
            recheck = verify_proof_with_lanky(
                report.winner.proof_certificate, check_each_step=True
            )
            assert recheck.verified is True

    def test_tier2_rejects_numerically_wrong_extra_candidate(self) -> None:
        stencil = _make_stencil_1d_term()
        i = lt.Var("i")
        x = lt.Var("x")
        # Deliberately wrong stencil (zero cost, wrong math): just x[i].
        wrong_candidate = lt.Subscript(x, i)

        opt = TieredRSIOptimizer(target="c", top_k=10, use_egraph=False)
        report = opt.optimize(
            stencil, extra_candidates=[wrong_candidate], sample_size=256
        )

        # Tier 2 must reject the wrong candidate even though its Tier 0 cost is lowest.
        assert report.tier2_failed >= 1
        assert report.winner.compiled_parity_err is not None
        assert report.winner.compiled_parity_err < 1e-13
        assert report.winner.strategy != "custom"

    def test_tier1_target_compatibility_gate_rejects_f64_when_unsupported(self) -> None:
        reg = BackendRegistry(load_builtins=True)
        no_fp64_caps = TargetCaps(
            name="fp32-only",
            kind="gpu",
            host_callable=False,
            requires_queue=False,
            address_spaces=frozenset({"global", "private"}),
            supports_shared_mem=False,
            supports_subgroups=False,
            supports_simd=False,
            simd_widths=(),
            supports_relaxed_simd=False,
            supports_fp64=False,
            supports_fp16=True,
            supports_bf16=False,
            supports_tensor_cores=False,
            supports_openmp=False,
            supports_mpi=False,
            c_flags_applicable=False,
            needs_constant_local_bounds=False,
        )
        reg.register(no_fp64_caps)

        opt = TieredRSIOptimizer(
            target="fp32-only", registry=reg, top_k=4, use_egraph=False
        )
        report = opt.optimize(
            _make_poly3_term(use_pow=True), run_tier2=False, run_tier3=False
        )
        assert report.tier1_passed == 0
        assert report.tier1_failed >= 2
        for entry in opt.tier1_cache.values():
            assert entry.passed is False
            assert any("supports_fp64=False" in msg for msg in entry.compat_errors)

    def test_multi_target_tier1_opencl_cuda_wasm(self) -> None:
        poly = _make_poly3_term(use_pow=True)
        for target in ("opencl", "cuda", "wasm"):
            opt = TieredRSIOptimizer(target=target, top_k=4, use_egraph=False)
            report = opt.optimize(poly, run_tier2=False, run_tier3=False)
            assert report.target == target
            assert report.tier1_passed >= 2
            assert report.tier1_failed == 0


# ===========================================================================
# 4. Tier 3 Fallback Compatibility (Simulated Released lanky without egraph)
# ===========================================================================


class TestTier3FallbackCompatibility:
    def test_graceful_fallback_when_lanky_egraph_missing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(rsi_loop, "has_lanky_egraph", lambda: False)
        monkeypatch.setattr(rsi_loop, "_load_lanky_egraph", lambda: None)

        poly = _make_poly3_term(use_pow=True)
        opt = TieredRSIOptimizer(target="c", top_k=6, use_egraph=True)
        report = opt.optimize(poly, sample_size=512)

        assert report.used_egraph is False
        assert report.cost_reduction_ratio >= 0.30
        assert report.winner.compiled_parity_err is not None
        assert report.winner.compiled_parity_err < 1e-13
        assert report.tier3_proof_attached is True
        assert report.tier3_proof_verified is True
        assert isinstance(report.winner.proof_certificate, FallbackEquivalenceProof)
        assert bool(report.proof_verification) is True
        assert "Proof" in str(report.winner.proof_certificate)

    def test_fallback_also_verifies_stencil_1d(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(rsi_loop, "has_lanky_egraph", lambda: False)
        monkeypatch.setattr(rsi_loop, "_load_lanky_egraph", lambda: None)

        stencil = _make_stencil_1d_term()
        opt = TieredRSIOptimizer(
            target="c", top_k=8, use_egraph=True, selection_policy="cost"
        )
        report = opt.optimize(stencil, sample_size=512)

        assert report.used_egraph is False
        assert report.cost_reduction_ratio >= 0.30
        assert report.tier3_proof_verified is True
        assert isinstance(report.winner.proof_certificate, FallbackEquivalenceProof)


# ===========================================================================
# 5. Strict Zero-loopy / Zero-eager-islpy Import Isolation Tests
# ===========================================================================


class TestImportIsolation:
    def _ast_imported_roots(self, path: Path) -> set[str]:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        roots: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    roots.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                roots.add(node.module.split(".")[0])
        return roots

    def test_static_ast_has_zero_loopy_imports(self) -> None:
        rsi_pkg = REPO_SRC / "loopty" / "perf" / "rsi_loop"
        py_files = sorted(rsi_pkg.glob("*.py")) if rsi_pkg.is_dir() else [
            REPO_SRC / "loopty" / "perf" / "rsi_loop.py"
        ]
        assert py_files
        roots: set[str] = set()
        for path in py_files:
            roots |= self._ast_imported_roots(path)
        assert "loopy" not in roots

    def test_subprocess_import_has_zero_loopy_and_zero_islpy(self) -> None:
        env = dict(os.environ)
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = (
            f"{REPO_SRC}{os.pathsep}{existing_pp}" if existing_pp else str(REPO_SRC)
        )

        # 1. Importing rsi_loop + Tier 0 arena ops imports neither loopy nor islpy.
        script_import = (
            "import sys\n"
            "import loopty.perf.rsi_loop as rsi\n"
            "opt = rsi.TieredRSIOptimizer(target='c', use_egraph=False)\n"
            "a = opt.arena\n"
            "x = a.var('x')\n"
            "root = a.add(a.mul(a.var('a'), a.pow(x, a.const(3))), a.var('d'))\n"
            "m = opt.cost_model.score(a, root)\n"
            "assert m.total_cost > 0\n"
            "assert 'loopy' not in sys.modules, 'loopy imported!'\n"
            "assert 'islpy' not in sys.modules, 'islpy imported!'\n"
        )
        res1 = subprocess.run(
            [sys.executable, "-c", script_import],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res1.returncode == 0, res1.stderr

        # 2. Full 4-tier optimization over a bare polynomial expr uses zero loopy.
        script_e2e = (
            "import sys\n"
            "import lanky.terms as lt\n"
            "from loopty.perf.rsi_loop import TieredRSIOptimizer\n"
            "a, b, c, d, x = (lt.Var(k) for k in ('a', 'b', 'c', 'd', 'x'))\n"
            "opt = TieredRSIOptimizer(target='c', top_k=6)\n"
            "rep = opt.optimize(a * x**3 + b * x**2 + c * x + d, sample_size=256)\n"
            "assert rep.cost_reduction_ratio >= 0.30\n"
            "assert rep.winner.compiled_parity_err is not None\n"
            "assert rep.winner.compiled_parity_err < 1e-13\n"
            "assert rep.tier3_proof_verified is True\n"
            "assert 'loopy' not in sys.modules, 'loopy imported during 4-tier RSI!'\n"
        )
        res2 = subprocess.run(
            [sys.executable, "-c", script_e2e],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res2.returncode == 0, res2.stderr
