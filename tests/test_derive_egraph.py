# SPDX-License-Identifier: MIT
"""Tests for proof-carrying E-graph optimization in ``loopty.derive.egraph_opt``."""

from __future__ import annotations

import ast
import ctypes
import math
import os
import shutil
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

import lanky.terms as lt
import numpy as np
import pymbolic.primitives as prim
import pytest
from lanky.prelude import Real

from loopty import Arr, Fin, kernel, reduce_sum
from loopty.backends.protocol import TargetCaps
from loopty.derive import egraph_opt
from loopty.derive.egraph_opt import (
    EGraphKernelResult,
    EGraphOptResult,
    FallbackEGraph,
    HardwareExprCost,
    arena_to_egraph,
    default_rules,
    egraph_to_arena,
    has_lanky_egraph,
    optimize_expr_egraph,
    optimize_kernel_egraph,
)
from loopty.ir.arena import ArenaCost, TermArena
from loopty.ir.lir import emit_c, lower_term_to_lir, verify_lir

REPO_SRC = Path(__file__).resolve().parents[1] / "src"


def _find_c_compiler() -> str | None:
    for candidate in ("cc", "gcc", "clang"):
        found = shutil.which(candidate)
        if found is not None:
            return found
    return None


def _compile_c_shared(c_source: str, tmp_path: Path, stem: str) -> ctypes.CDLL:
    cc = _find_c_compiler()
    if cc is None:
        pytest.skip("No C compiler available in PATH")
    src_path = tmp_path / f"{stem}.c"
    suffix = ".dylib" if sys.platform == "darwin" else ".so"
    lib_path = tmp_path / f"lib{stem}{suffix}"
    src_path.write_text(c_source, encoding="utf-8")
    cmd = [
        cc,
        "-std=c99",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-shared",
        "-fPIC",
        str(src_path),
        "-o",
        str(lib_path),
        "-lm",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, (
        f"C compilation failed ({res.returncode}):\n"
        f"STDERR:\n{res.stderr}\nSOURCE:\n{c_source}"
    )
    return ctypes.CDLL(str(lib_path))


def _expr_depth(expr: Any) -> int:
    if not expr.children:
        return 0
    return 1 + max(_expr_depth(c) for c in expr.children)


# ===========================================================================
# 1. Polynomial Optimization & Proof-Carrying Equivalence Tests
# ===========================================================================


class TestPolynomialOptimization:
    def test_quadratic_horner_scalar_cpu(self) -> None:
        a, b, c, x = map(lt.Var, "abcx")
        poly = a * x * x + b * x + c

        res = optimize_expr_egraph(
            poly,
            cost_model=HardwareExprCost.scalar_cpu(),
            verify=True,
        )
        assert isinstance(res, EGraphOptResult)
        assert res.improved
        assert res.cost_after < res.cost_before
        assert res.verified
        assert res.verification is not None and res.verification.verified
        assert len(res.proof) >= 1
        assert res.lemmas_used & {"poly.horner_step", "poly.horner_step_left"}

        counts = res.optimized_egraph_expr.op_counts()
        assert counts.get("fma", 0) == 0
        assert counts.get("mul", 0) == 2
        assert counts.get("add", 0) == 2

        # Numerical parity via TermArena evaluation.
        env = {"a": 2.5, "b": -1.25, "c": 3.75, "x": 1.5}
        assert res.arena.evaluate(res.root_after, env) == pytest.approx(
            res.arena.evaluate(res.root_before, env)
        )

    def test_quadratic_fma_simd_or_gpu(self) -> None:
        a, b, c, x = map(lt.Var, "abcx")
        poly = a * x * x + b * x + c

        res = optimize_expr_egraph(
            poly,
            cost_model=HardwareExprCost.simd_fma(),
            verify=True,
        )
        assert res.improved
        assert res.cost_after < res.cost_before
        assert res.verified
        assert res.lemmas_used & {"poly.horner_step", "poly.horner_step_left"}
        assert "ring.fma_group" in res.lemmas_used

        counts = res.optimized_egraph_expr.op_counts()
        assert counts.get("fma", 0) == 2
        assert counts.get("mul", 0) == 0
        assert counts.get("add", 0) == 0

        env = {"a": 1.7, "b": -0.6, "c": 4.2, "x": -2.3}
        fma_fn = getattr(math, "fma", lambda u, v, w: u * v + w)
        assert res.arena.evaluate(
            res.root_after, env, funcs={"fma": fma_fn}
        ) == pytest.approx(res.arena.evaluate(res.root_before, env))

    def test_accepts_pymbolic_and_arena_inputs(self) -> None:
        a, b, c, x = map(prim.Variable, "abcx")
        pym_poly = a * x * x + b * x + c

        res_pym = optimize_expr_egraph(
            pym_poly,
            cost_model=HardwareExprCost.simd_fma(),
            dialect="pymbolic",
            verify=True,
        )
        assert res_pym.improved
        assert res_pym.verified
        assert isinstance(res_pym.optimized_expr, prim.Call)
        assert res_pym.optimized_egraph_expr.op_counts().get("fma", 0) == 2

        # Also accept a (TermArena, NodeId) pair directly.
        arena = TermArena()
        nid = arena.intern_expr(pym_poly)
        res_arena = optimize_expr_egraph(
            (arena, nid),
            cost_model=HardwareExprCost.scalar_cpu(),
            verify=True,
        )
        assert res_arena.improved
        assert res_arena.verified
        assert res_arena.optimized_egraph_expr.op_counts().get("mul", 0) == 2


# ===========================================================================
# 2. Target-Aware Cost Model Tests (Horner vs FMA vs Estrin Low-Depth)
# ===========================================================================


class TestTargetAwareCostModel:
    def test_cubic_target_selects_horner_vs_horner_fma_vs_estrin_fma(self) -> None:
        a, b, c, d, x = map(lt.Var, "abcdx")
        cubic = a * (x**3) + b * (x**2) + c * x + d

        # 1. Scalar CPU (target="c"): minimal mul-count Horner, no FMA.
        res_cpu = optimize_expr_egraph(cubic, target="c", verify=True)
        cpu_counts = res_cpu.optimized_egraph_expr.op_counts()
        assert res_cpu.improved and res_cpu.verified
        assert cpu_counts.get("pow", 0) == 0
        assert cpu_counts.get("fma", 0) == 0
        assert cpu_counts.get("mul", 0) == 3

        # 2. Serial FMA CPU (prefer_fma=True, depth_weight=0): 3-deep Horner-FMA.
        res_hf = optimize_expr_egraph(
            cubic,
            cost_model=HardwareExprCost.for_target(
                "c", prefer_fma=True, depth_weight=0.0
            ),
            verify=True,
        )
        hf_counts = res_hf.optimized_egraph_expr.op_counts()
        assert res_hf.improved and res_hf.verified
        assert hf_counts.get("fma", 0) == 3
        assert hf_counts.get("mul", 0) == 0
        assert _expr_depth(res_hf.optimized_egraph_expr) == 3

        # 3. GPU wide pipe (target="cuda"): low-depth Estrin-FMA (depth 2 < 3).
        res_gpu = optimize_expr_egraph(cubic, target="cuda", verify=True)
        gpu_counts = res_gpu.optimized_egraph_expr.op_counts()
        assert res_gpu.improved and res_gpu.verified
        assert gpu_counts.get("fma", 0) == 3
        assert gpu_counts.get("mul", 0) == 1
        assert _expr_depth(res_gpu.optimized_egraph_expr) == 2

    def test_for_target_presets_and_custom_target_caps(self) -> None:
        c_cost = HardwareExprCost.for_target("c")
        cuda_cost = HardwareExprCost.for_target("cuda")
        opencl_cost = HardwareExprCost.for_target("opencl")
        wasm_cost = HardwareExprCost.for_target("wasm")

        assert not c_cost.fma_beneficial
        assert c_cost.depth_weight == 0.0
        assert cuda_cost.fma_beneficial and cuda_cost.depth_weight > 0.0
        assert opencl_cost.fma_beneficial and opencl_cost.depth_weight > 0.0
        assert wasm_cost.fma_beneficial

        custom_scalar = TargetCaps(
            name="scalar_riscv",
            kind="cpu",
            host_callable=True,
            requires_queue=False,
            address_spaces=frozenset({"global", "private"}),
            supports_shared_mem=False,
            supports_subgroups=False,
            supports_simd=False,
            simd_widths=(),
            supports_relaxed_simd=False,
            supports_fp64=True,
            supports_fp16=False,
            supports_bf16=False,
            supports_tensor_cores=False,
            supports_openmp=False,
            supports_mpi=False,
            c_flags_applicable=True,
            needs_constant_local_bounds=False,
        )
        riscv_cost = HardwareExprCost.for_target(custom_scalar)
        assert riscv_cost.target_name == "scalar_riscv"
        assert not riscv_cost.fma_beneficial
        assert riscv_cost.depth_weight == 0.0

    def test_cost_model_validation(self) -> None:
        with pytest.raises(ValueError, match="finite non-negative"):
            HardwareExprCost(mul_cost=-1.0)
        with pytest.raises(ValueError, match="finite non-negative"):
            HardwareExprCost(depth_weight=float("nan"))


# ===========================================================================
# 3. TermArena <-> EGraph Round-Trip Bridge Tests
# ===========================================================================


class TestArenaEGraphBridge:
    def test_round_trip_all_core_ops(self) -> None:
        arena = TermArena()
        x = arena.var("x")
        y = arena.var("y")
        i = arena.var("i")
        j = arena.var("j")
        n = arena.var("n")

        roots = [
            arena.const(True),
            arena.const(42),
            arena.const(3.25),
            arena.add(x, y, arena.const(1.0)),
            arena.sub(x, y),
            arena.mul(x, x, y),
            arena.div(x, y),
            arena.floordiv(i, arena.const(2)),
            arena.mod(i, arena.const(3)),
            arena.pow(x, arena.const(2)),
            arena.neg(x),
            arena.min_(x, y),
            arena.max_(x, y),
            arena.logical_and(
                arena.cmp("<", i, n),
                arena.logical_not(arena.cmp("==", j, arena.const(0))),
            ),
            arena.logical_or(arena.cmp("<=", i, j), arena.cmp(">", x, y)),
            arena.select(arena.cmp(">", x, arena.const(0.0)), x, arena.const(0.0)),
            arena.load("A", i),
            arena.load("M", i, j),
            arena.call("fma", x, y, arena.const(1.0)),
            arena.call("abs", x),
            arena.call("sqrt", arena.call("abs", x)),
            arena.let(
                "t", arena.mul(x, y), arena.add(arena.var("t"), arena.const(1.0))
            ),
            arena.reduce(
                "sum", ("k",), arena.load("A", arena.var("k")), ((arena.const(0), n),)
            ),
        ]

        for nid in roots:
            eg, cid = arena_to_egraph(arena, nid)
            expr = eg.expr_of(cid)
            rt_nid = egraph_to_arena(expr, arena)
            assert rt_nid == nid, (
                f"Round-trip NodeId mismatch for {arena.format_node(nid)}"
            )

    def test_dag_sharing_preserved_in_arena_to_egraph(self) -> None:
        arena = TermArena()
        x = arena.var("x")
        shared = arena.add(arena.mul(x, arena.const(2.0)), arena.const(1.0))
        root = arena.mul(shared, shared)

        eg, cid = arena_to_egraph(arena, root)
        # Shared subexpression is hash-consed once in the E-graph.
        assert eg.num_nodes == arena.node_count(root)
        assert egraph_to_arena(eg.expr_of(cid), arena) == root

    def test_fraction_constant_conversion(self) -> None:
        arena = TermArena()
        eg_expr = egraph_opt.FallbackExpr("const", (), Fraction(3, 2))
        nid = egraph_to_arena(eg_expr, arena)
        assert arena.literals[nid] == pytest.approx(1.5)

        int_frac = egraph_opt.FallbackExpr("const", (), Fraction(4, 2))
        nid_int = egraph_to_arena(int_frac, arena)
        assert arena.literals[nid_int] == 2
        assert type(arena.literals[nid_int]) is int


# ===========================================================================
# 4. Full @kernel Optimization + C99 Compilation Numerical Parity Tests
# ===========================================================================


@kernel
def _k_poly_quad(
    x: Arr[Fin[n], Real],  # noqa: F821
    a: Arr[Fin[n], Real],  # noqa: F821
    b: Arr[Fin[n], Real],  # noqa: F821
    c: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    for i in y.dom:
        y[i] = a[i] * x[i] * x[i] + b[i] * x[i] + c[i]


@kernel
def _k_poly_cubic(
    x: Arr[Fin[n], Real],  # noqa: F821
    a: Arr[Fin[n], Real],  # noqa: F821
    b: Arr[Fin[n], Real],  # noqa: F821
    c: Arr[Fin[n], Real],  # noqa: F821
    d: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    for i in y.dom:
        y[i] = a[i] * x[i] ** 3 + b[i] * x[i] ** 2 + c[i] * x[i] + d[i]


@kernel
def _k_poly_reduce_sum(
    x: Arr[Fin[n], Real],  # noqa: F821
    a: Arr[Fin[n], Real],  # noqa: F821
    b: Arr[Fin[n], Real],  # noqa: F821
    c: Arr[Fin[n], Real],  # noqa: F821
    out: Arr[Fin[1], Real],  # noqa: F821
):
    out[0] = reduce_sum(a[i] * x[i] * x[i] + b[i] * x[i] + c[i] for i in x.dom)


class TestKernelOptimizationAndCParity:
    def test_quadratic_kernel_horner_and_fma_c_parity(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(2025)
        n_val = 64
        x_np = rng.standard_normal(n_val).astype(np.float64)
        a_np = rng.standard_normal(n_val).astype(np.float64)
        b_np = rng.standard_normal(n_val).astype(np.float64)
        c_np = rng.standard_normal(n_val).astype(np.float64)

        y_ref = Arr.zeros(n_val)
        _k_poly_quad(
            Arr.from_numpy(x_np.copy()),
            Arr.from_numpy(a_np.copy()),
            Arr.from_numpy(b_np.copy()),
            Arr.from_numpy(c_np.copy()),
            y_ref,
        )

        # Optimize for scalar CPU (Horner) and FMA/GPU (FMA).
        configs = [
            ("horner_cpu", {"target": "c"}, False),
            ("fma_gpu", {"target": "cuda"}, True),
        ]
        for tag, kwargs, expect_fma in configs:
            res = optimize_kernel_egraph(_k_poly_quad, verify=True, **kwargs)
            assert isinstance(res, EGraphKernelResult)
            assert res.improved
            assert res.all_verified
            assert res.skipped_stmts == ()
            assert isinstance(res.arena_cost_before, ArenaCost)
            assert isinstance(res.arena_cost_after, ArenaCost)
            assert res.kernel.term == res.term
            from loopty.schedule.rewrites import evidence_of

            ev = evidence_of(res.kernel.term)
            assert ev is not None and ev.source is _k_poly_quad.term
            assert res.lemmas_used & {"poly.horner_step", "poly.horner_step_left"}
            if expect_fma:
                assert "ring.fma_group" in res.lemmas_used

            lir = lower_term_to_lir(res.term)
            assert verify_lir(lir) == []
            c_src = emit_c(lir)
            if expect_fma:
                assert "fma(" in c_src
            else:
                assert "fma(" not in c_src

            lib = _compile_c_shared(c_src, tmp_path, f"poly_quad_{tag}")
            fn = lib._k_poly_quad
            fn.argtypes = [
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
                ctypes.c_int64,
            ]
            y_c = np.full(n_val, -999.0, dtype=np.float64)
            fn(
                x_np.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                a_np.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                b_np.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                c_np.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                y_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                n_val,
            )
            np.testing.assert_allclose(y_c, y_ref.numpy(), rtol=1e-13, atol=1e-13)

    def test_cubic_kernel_horner_and_estrin_fma_c_parity(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(99)
        n_val = 48
        x_np = rng.standard_normal(n_val).astype(np.float64)
        a_np = rng.standard_normal(n_val).astype(np.float64)
        b_np = rng.standard_normal(n_val).astype(np.float64)
        c_np = rng.standard_normal(n_val).astype(np.float64)
        d_np = rng.standard_normal(n_val).astype(np.float64)

        y_ref = Arr.zeros(n_val)
        _k_poly_cubic(
            Arr.from_numpy(x_np.copy()),
            Arr.from_numpy(a_np.copy()),
            Arr.from_numpy(b_np.copy()),
            Arr.from_numpy(c_np.copy()),
            Arr.from_numpy(d_np.copy()),
            y_ref,
        )

        res_gpu = optimize_kernel_egraph(_k_poly_cubic, target="cuda", verify=True)
        assert res_gpu.improved
        assert res_gpu.all_verified

        lir = lower_term_to_lir(res_gpu.term)
        assert verify_lir(lir) == []
        c_src = emit_c(lir)
        assert "pow(" not in c_src
        assert "fma(" in c_src

        lib = _compile_c_shared(c_src, tmp_path, "poly_cubic_estrin_fma")
        fn = lib._k_poly_cubic
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
        ]
        y_c = np.zeros(n_val, dtype=np.float64)
        fn(
            x_np.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            a_np.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            b_np.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            c_np.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            d_np.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            y_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            n_val,
        )
        np.testing.assert_allclose(y_c, y_ref.numpy(), rtol=1e-13, atol=1e-13)

    def test_reduction_kernel_body_optimization_and_c_parity(
        self, tmp_path: Path
    ) -> None:
        rng = np.random.default_rng(314)
        n_val = 32
        x_np = rng.standard_normal(n_val).astype(np.float64)
        a_np = rng.standard_normal(n_val).astype(np.float64)
        b_np = rng.standard_normal(n_val).astype(np.float64)
        c_np = rng.standard_normal(n_val).astype(np.float64)

        out_ref = Arr.zeros(1)
        _k_poly_reduce_sum(
            Arr.from_numpy(x_np.copy()),
            Arr.from_numpy(a_np.copy()),
            Arr.from_numpy(b_np.copy()),
            Arr.from_numpy(c_np.copy()),
            out_ref,
        )

        # Pass raw Term directly as well (not only @kernel).
        res = optimize_kernel_egraph(
            _k_poly_reduce_sum.term, target="cuda", verify=True
        )
        assert res.improved
        assert res.all_verified

        lir = lower_term_to_lir(res.term)
        assert verify_lir(lir) == []
        c_src = emit_c(lir)
        assert "fma(" in c_src

        lib = _compile_c_shared(c_src, tmp_path, "poly_reduce_sum_fma")
        fn = lib._k_poly_reduce_sum
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
        ]
        out_c = np.zeros(1, dtype=np.float64)
        fn(
            x_np.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            a_np.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            b_np.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            c_np.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            n_val,
        )
        np.testing.assert_allclose(out_c, out_ref.numpy(), rtol=1e-12, atol=1e-12)


# ===========================================================================
# 5. lanky.egraph-Native Features (runs on lanky main, cleanly skips on 0.12.1)
# ===========================================================================


@pytest.mark.skipif(
    not has_lanky_egraph(),
    reason="requires lanky.egraph (lanky >= 0.13 / main)",
)
class TestLankyEGraphNative:
    def test_cost_model_converts_to_op_cost_model(self) -> None:
        from lanky.egraph import OpCostModel

        hw = HardwareExprCost.gpu()
        op_cm = hw.to_lanky_cost_model()
        assert isinstance(op_cm, OpCostModel)
        assert op_cm.fma_cost == pytest.approx(hw.effective_fma_cost)
        assert op_cm.depth_weight == pytest.approx(hw.depth_weight)

    def test_egraph_invariants_and_custom_domain_rule(self) -> None:
        from lanky.egraph import EGraph, PatNode, PatVar, RewriteRule, replay_proof

        # Custom domain rule: sq(x) -> x * x
        px = PatVar("x")
        sq_rule = RewriteRule(
            "expand_sq",
            PatNode("call", (px,), "sq"),
            px * px,
            lemma_ref="domain.sq_def",
        )

        a, b, c, x = map(lt.Var, "abcx")
        expr = a * lt.Call(lt.Var("sq"), (x,)) + b * x + c
        res = optimize_expr_egraph(
            expr,
            cost_model=HardwareExprCost.simd_fma(),
            extra_rules=[sq_rule],
            verify=False,
        )
        assert res.backend == "lanky.egraph"
        assert res.improved
        assert "domain.sq_def" in res.lemmas_used
        assert res.lemmas_used & {"poly.horner_step", "poly.horner_step_left"}
        assert "ring.fma_group" in res.lemmas_used
        assert res.optimized_egraph_expr.op_counts().get("fma", 0) == 2

        active_rules = default_rules(
            include_horner=True, include_fma=True, extra_rules=[sq_rule]
        )
        assert replay_proof(res.proof, active_rules)

        # Verify arena_to_egraph returns a real EGraph satisfying invariants.
        eg, cid = arena_to_egraph(res.arena, res.root_after)
        assert isinstance(eg, EGraph)
        eg.check_invariants()
        assert egraph_to_arena(eg.expr_of(cid), res.arena) == res.root_after

    def test_ring_distributive_cancellation_and_depth_balancing(self) -> None:
        a, b, c, d, x, y = map(lt.Var, "abcdxy")

        # Distributive cancellation via RING_RULES: (a*x + a*y) - a*(x + y) -> 0
        cancel_expr = (a * x + a * y) - a * (x + y)
        res_cancel = optimize_expr_egraph(
            cancel_expr,
            rules="ring",
            cost_model=HardwareExprCost.scalar_cpu(),
            max_iters=4,
            max_nodes=800,
            verify=True,
        )
        assert res_cancel.backend == "lanky.egraph"
        assert res_cancel.optimized_expr == 0
        assert res_cancel.verified

        # Balanced depth-2 tree for ((a + b) + c) + d under positive depth_weight.
        chain = ((a + b) + c) + d
        res_bal = optimize_expr_egraph(
            chain,
            cost_model=HardwareExprCost(
                add_cost=1.0, depth_weight=5.0, prefer_fma=False
            ),
            verify=True,
        )
        assert res_bal.backend == "lanky.egraph"
        assert _expr_depth(res_bal.optimized_egraph_expr) == 2
        assert res_bal.verified


# ===========================================================================
# 6. Fallback Compatibility & Zero-loopy Isolation Tests
# ===========================================================================


class TestFallbackAndZeroLoopyIsolation:
    def test_fallback_adapter_works_without_lanky_egraph(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(egraph_opt, "_load_lanky_egraph", lambda: None)
        assert not has_lanky_egraph()

        # Round-trip through FallbackEGraph.
        arena = TermArena()
        x = arena.var("x")
        root = arena.add(
            arena.mul(arena.var("a"), x, x),
            arena.mul(arena.var("b"), x),
            arena.var("c"),
        )
        eg, cid = arena_to_egraph(arena, root)
        assert isinstance(eg, FallbackEGraph)
        assert egraph_to_arena(eg.expr_of(cid), arena) == root

        # Quadratic Horner vs FMA.
        a, b, c, d, vx = map(lt.Var, "abcdx")
        quad = a * vx * vx + b * vx + c
        res_h = optimize_expr_egraph(quad, target="c", verify=True)
        res_f = optimize_expr_egraph(quad, target="cuda", verify=True)
        assert res_h.backend == "fallback" and res_h.improved and res_h.verified
        assert res_h.optimized_egraph_expr.op_counts().get("mul", 0) == 2
        assert res_f.backend == "fallback" and res_f.improved and res_f.verified
        assert res_f.optimized_egraph_expr.op_counts().get("fma", 0) == 2

        # Cubic Estrin-FMA vs Horner.
        cubic = a * (vx**3) + b * (vx**2) + c * vx + d
        res_cub_gpu = optimize_expr_egraph(cubic, target="cuda", verify=True)
        assert res_cub_gpu.backend == "fallback"
        assert res_cub_gpu.improved and res_cub_gpu.verified
        assert _expr_depth(res_cub_gpu.optimized_egraph_expr) == 2

        # Kernel optimization in fallback mode.
        kres = optimize_kernel_egraph(_k_poly_quad, target="cuda", verify=True)
        assert kres.backend == "fallback"
        assert kres.improved and kres.all_verified

    def test_static_ast_zero_loopy_imports(self) -> None:
        pkg_dir = REPO_SRC / "loopty" / "derive" / "egraph_opt"
        py_files = sorted(pkg_dir.rglob("*.py"))
        assert len(py_files) >= 2
        roots: set[str] = set()
        for path in py_files:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        roots.add(alias.name.split(".")[0])
                elif isinstance(node, ast.ImportFrom) and node.module:
                    roots.add(node.module.split(".")[0])
        assert "loopy" not in roots
        assert "islpy" not in roots
        assert "sympy" not in roots

    def test_runtime_subprocess_zero_loopy_and_lazy_import(self) -> None:
        env = dict(os.environ)
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = (
            f"{REPO_SRC}{os.pathsep}{existing_pp}" if existing_pp else str(REPO_SRC)
        )
        script = (
            "import sys\n"
            "import loopty.derive.egraph_opt as eo\n"
            "assert 'loopy' not in sys.modules, 'loopy eagerly imported'\n"
            "assert 'islpy' not in sys.modules, 'islpy eagerly imported'\n"
            "assert 'lanky' not in sys.modules, 'lanky eagerly imported'\n"
            "assert 'numpy' not in sys.modules, 'numpy eagerly imported'\n"
            "cm = eo.HardwareExprCost.for_target('cuda')\n"
            "assert cm.fma_beneficial\n"
            "assert 'loopy' not in sys.modules, 'loopy imported by HardwareExprCost'\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
