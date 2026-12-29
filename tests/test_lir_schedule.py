# SPDX-License-Identifier: MIT
"""Tests for LIRSchedule island transforms, Lanky contracts, and Schedule bridge."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import lanky
import numpy as np
import pytest

import loopty
import loopty.ir
from loopty.backends.aot import AOTKernelSpec
from loopty.backends.loopy_outline import execute_hybrid_lir_loopy
from loopty.ir.lir import (
    BOOL,
    F64,
    I64,
    AddressSpace,
    LIRAffineRegion,
    LIRAlloc,
    LIRAtomic,
    LIRBinary,
    LIRCall,
    LIRConst,
    LIRFor,
    LIRIf,
    LIRKernel,
    LIRLet,
    LIRLoad,
    LIRParam,
    LIRStore,
    LIRVar,
    LIRWhile,
    verify_lir,
)
from loopty.ir.lir_schedule import (
    EVIDENCE_LABELS,
    DisjointWriteContract,
    LIRAffineRegionInfo,
    LIRLiftError,
    LIRSchedule,
    LIRTransformError,
    LIRTransformRecord,
    lift_region_to_schedule,
)

REPO_SRC = Path(__file__).resolve().parents[1] / "src"


# ---------------------------------------------------------------------------
# Realistic Enclosing Non-Affine LIR Kernel Builders
# ---------------------------------------------------------------------------


def _make_csr_spmm_kernel() -> LIRKernel:
    """CSR SpMM with 0 initial affine islands (indirect B[col_idx[p], j])."""
    n_rows = LIRVar("n_rows", I64)
    n_cols = LIRVar("n_cols", I64)
    nnz = LIRVar("nnz", I64)
    k = LIRVar("k", I64)
    row = LIRVar("row", I64)
    p = LIRVar("p", I64)
    j = LIRVar("j", I64)

    return LIRKernel(
        name="csr_spmm",
        params=(
            LIRParam("y", F64, shape=(n_rows, k)),
            LIRParam(
                "row_ptr",
                I64,
                shape=(LIRBinary("+", n_rows, LIRConst(1, I64), I64),),
                readonly=True,
            ),
            LIRParam("col_idx", I64, shape=(nnz,), readonly=True),
            LIRParam("vals", F64, shape=(nnz,), readonly=True),
            LIRParam("b_mat", F64, shape=(n_cols, k), readonly=True),
            LIRParam("n_rows", I64),
            LIRParam("n_cols", I64),
            LIRParam("nnz", I64),
            LIRParam("k", I64),
        ),
        body=(
            LIRFor(
                var="row",
                start=0,
                stop=n_rows,
                step=1,
                body=(
                    LIRLet("row_start", LIRLoad("row_ptr", (row,), I64)),
                    LIRLet(
                        "row_end",
                        LIRLoad(
                            "row_ptr",
                            (LIRBinary("+", row, LIRConst(1, I64), I64),),
                            I64,
                        ),
                    ),
                    LIRFor(
                        var="p",
                        start=LIRVar("row_start", I64),
                        stop=LIRVar("row_end", I64),
                        step=1,
                        body=(
                            LIRFor(
                                var="j",
                                start=0,
                                stop=k,
                                step=1,
                                body=(
                                    LIRStore(
                                        "y",
                                        (row, j),
                                        LIRBinary(
                                            "*",
                                            LIRLoad("vals", (p,), F64),
                                            LIRLoad(
                                                "b_mat",
                                                (LIRLoad("col_idx", (p,), I64), j),
                                                F64,
                                            ),
                                            F64,
                                        ),
                                        op="+",
                                    ),
                                ),
                            ),
                        ),
                    ),
                ),
            ),
        ),
    )


def _make_mixed_leaf_scatter_kernel() -> LIRKernel:
    """Mixed loop: affine leaf computation followed by non-affine indirect scatter."""
    n = LIRVar("n", I64)
    m = LIRVar("m", I64)
    i = LIRVar("i", I64)

    return LIRKernel(
        name="mixed_leaf_scatter",
        params=(
            LIRParam("tmp", F64, shape=(n,)),
            LIRParam("out", F64, shape=(m,)),
            LIRParam("a", F64, shape=(n,), readonly=True),
            LIRParam("b", F64, shape=(n,), readonly=True),
            LIRParam("w", F64, shape=(n,), readonly=True),
            LIRParam("target_idx", I64, shape=(n,), readonly=True),
            LIRParam("n", I64),
            LIRParam("m", I64),
        ),
        body=(
            LIRFor(
                var="i",
                start=0,
                stop=n,
                step=1,
                body=(
                    # Statement 0: pure affine compute.
                    LIRStore(
                        "tmp",
                        (i,),
                        LIRBinary(
                            "*",
                            LIRLoad("w", (i,), F64),
                            LIRBinary(
                                "+",
                                LIRLoad("a", (i,), F64),
                                LIRBinary(
                                    "*",
                                    LIRConst(2.0, F64),
                                    LIRLoad("b", (i,), F64),
                                    F64,
                                ),
                                F64,
                            ),
                            F64,
                        ),
                    ),
                    # Statement 1: non-affine indirect scatter.
                    LIRStore(
                        "out",
                        (LIRLoad("target_idx", (i,), I64),),
                        LIRLoad("tmp", (i,), F64),
                        op="+",
                    ),
                ),
            ),
        ),
    )


def _make_damped_jacobi_while_kernel() -> LIRKernel:
    """Iterative LIRWhile loop with hoistable loop-invariant loads + affine stencil."""
    n = LIRVar("n", I64)
    tol = LIRVar("tol", F64)
    max_iters = LIRVar("max_iters", I64)
    i = LIRVar("i", I64)
    resid = LIRVar("resid", F64)
    iters = LIRVar("iters", I64)
    omega = LIRVar("omega", F64)
    one_minus_omega = LIRVar("one_minus_omega", F64)

    relax_region = LIRAffineRegion(
        name="relax_step",
        body=(
            LIRFor(
                var="i",
                start=1,
                stop=LIRBinary("-", n, LIRConst(1, I64), I64),
                step=1,
                body=(
                    LIRStore(
                        "u_next",
                        (i,),
                        LIRBinary(
                            "+",
                            LIRBinary(
                                "*",
                                one_minus_omega,
                                LIRLoad("u", (i,), F64),
                                F64,
                            ),
                            LIRBinary(
                                "*",
                                LIRBinary("*", LIRConst(0.5, F64), omega, F64),
                                LIRBinary(
                                    "+",
                                    LIRBinary(
                                        "+",
                                        LIRLoad(
                                            "u",
                                            (LIRBinary("-", i, LIRConst(1, I64), I64),),
                                            F64,
                                        ),
                                        LIRLoad(
                                            "u",
                                            (LIRBinary("+", i, LIRConst(1, I64), I64),),
                                            F64,
                                        ),
                                        F64,
                                    ),
                                    LIRLoad("rhs", (i,), F64),
                                    F64,
                                ),
                                F64,
                            ),
                            F64,
                        ),
                    ),
                ),
            ),
        ),
        inputs=("u", "rhs"),
        outputs=("u_next",),
        params=("n", "omega", "one_minus_omega"),
    )

    copy_and_resid = LIRFor(
        var="i",
        start=1,
        stop=LIRBinary("-", n, LIRConst(1, I64), I64),
        step=1,
        body=(
            LIRLet(
                "diff",
                LIRCall(
                    "abs",
                    (
                        LIRBinary(
                            "-",
                            LIRLoad("u_next", (i,), F64),
                            LIRLoad("u", (i,), F64),
                            F64,
                        ),
                    ),
                    F64,
                ),
            ),
            LIRIf(
                cond=LIRBinary(">", LIRVar("diff", F64), resid, BOOL),
                then_body=(
                    LIRStore(
                        "resid",
                        (),
                        LIRVar("diff", F64),
                        address_space=AddressSpace.PRIVATE,
                    ),
                ),
            ),
            LIRStore("u", (i,), LIRLoad("u_next", (i,), F64)),
        ),
    )

    return LIRKernel(
        name="damped_jacobi_while",
        params=(
            LIRParam("u", F64, shape=(n,)),
            LIRParam("u_next", F64, shape=(n,)),
            LIRParam("rhs", F64, shape=(n,), readonly=True),
            LIRParam("cfg", F64, shape=(1,), readonly=True),
            LIRParam("iter_out", I64, shape=(1,)),
            LIRParam("n", I64),
            LIRParam("tol", F64),
            LIRParam("max_iters", I64),
        ),
        body=(
            LIRAlloc("resid", F64, shape=(), init=LIRConst(1.0e9, F64)),
            LIRAlloc("iters", I64, shape=(), init=LIRConst(0, I64)),
            LIRWhile(
                name="relax_while",
                cond=LIRBinary(">", resid, tol, BOOL),
                max_iters=max_iters,
                body=(
                    # Loop-invariant read-only load & arithmetic inside LIRWhile.
                    LIRLet("omega", LIRLoad("cfg", (LIRConst(0, I64),), F64)),
                    LIRLet(
                        "one_minus_omega",
                        LIRBinary("-", LIRConst(1.0, F64), omega, F64),
                    ),
                    relax_region,
                    LIRStore(
                        "resid",
                        (),
                        LIRConst(0.0, F64),
                        address_space=AddressSpace.PRIVATE,
                    ),
                    copy_and_resid,
                    LIRStore(
                        "iters",
                        (),
                        LIRConst(1, I64),
                        address_space=AddressSpace.PRIVATE,
                        op="+",
                    ),
                ),
            ),
            LIRStore("iter_out", (LIRConst(0, I64),), iters),
        ),
    )


def _make_indirect_scatter_kernel() -> LIRKernel:
    """Indirect scatter out[perm[i]] += scale * x[i] for Lanky contract tests."""
    n = LIRVar("n", I64)
    i = LIRVar("i", I64)
    return LIRKernel(
        name="perm_scatter",
        params=(
            LIRParam("out", F64, shape=(n,)),
            LIRParam("x", F64, shape=(n,), readonly=True),
            LIRParam("perm", I64, shape=(n,), readonly=True),
            LIRParam("scale", F64),
            LIRParam("n", I64),
        ),
        body=(
            LIRFor(
                var="i",
                start=0,
                stop=n,
                step=1,
                body=(
                    LIRStore(
                        "out",
                        (LIRLoad("perm", (i,), I64),),
                        LIRBinary(
                            "*",
                            LIRVar("scale", F64),
                            LIRLoad("x", (i,), F64),
                            F64,
                        ),
                        op="+",
                    ),
                ),
            ),
        ),
    )


# ---------------------------------------------------------------------------
# 1. CSR SpMM End-to-End Demo (0 islands -> stage_gather + chunk_ragged + on_region)
# ---------------------------------------------------------------------------


class TestCSRSpMMEndToEnd:
    def test_csr_spmm_island_creation_schedule_and_parity(self) -> None:
        """0 islands -> stage_gather + chunk_ragged + parallelize + on_region."""
        knl = _make_csr_spmm_kernel()
        sched0 = LIRSchedule(knl)

        # Starts with ZERO affine islands!
        assert sched0.regions() == ()
        assert sched0.history == ()

        # Shape the enclosing non-affine CSR loop to create a fixed-shape affine island.
        sched1 = sched0.stage_gather("p", "b_mat", into="b_buf")
        assert len(sched1.regions()) == 1
        assert sched1.history[-1].transform == "stage_gather"
        assert sched1.history[-1].evidence == "structural-checked"
        assert sched0.regions() == ()  # Immutability preserved!

        sched2 = sched1.chunk_ragged("p", 4, region_name="spmm_chunk4")
        regs2 = sched2.regions()
        explicit_regs = [reg for reg in regs2 if reg.explicit]
        assert len(explicit_regs) == 1
        r = explicit_regs[0]
        assert isinstance(r, LIRAffineRegionInfo)
        assert r.name == "spmm_chunk4"
        assert r.explicit is True
        assert r.outputs == ("y",)
        assert "b_buf" in r.inputs and "vals" in r.inputs
        assert r.loop_vars == ("dp", "j")
        assert r.liftable is True

        sched3 = sched2.parallelize_disjoint("row")
        assert sched3.history[-1].evidence == "structural-checked"
        assert isinstance(sched3.kernel.body[0], LIRFor)
        assert sched3.kernel.body[0].parallel is True

        # Transform the brand-new island with Loopty's checked Schedule + optimize_lir!
        sched4 = sched3.on_region(
            "spmm_chunk4",
            lambda s: s.unroll(s.dp).split(s.j, 4).vectorize(s.j.inner, 4),
            optimize=True,
            strict_soundness=True,
        ).optimize_lir()

        assert verify_lir(sched4.kernel) == []
        assert any(
            rec.transform == "on_region" and rec.evidence == "ISL-decided"
            for rec in sched4.history
        )
        assert all(rec.evidence in EVIDENCE_LABELS for rec in sched4.history)

        c_src = sched4.emit_c(openmp=True)
        assert "#pragma omp parallel for" in c_src
        assert "pragma" in c_src

        # AOT packaging works with zero loopy.
        aot_spec = sched4.to_aot_spec(description="Scheduled CSR SpMM")
        assert isinstance(aot_spec, AOTKernelSpec)
        assert aot_spec.source is sched4.kernel

        # Numerical parity against NumPy (including empty & remainder rows).
        rng = np.random.default_rng(123)
        n_rows, n_cols, k = 10, 14, 15
        row_ptr = [0]
        col_idx_list: list[int] = []
        # Include empty row (0), short row (2), exact multiple (4, 8), and ragged (7).
        row_nnzs = [0, 2, 4, 7, 8, 1, 5, 0, 9, 3]
        for cnt in row_nnzs:
            cols = sorted(int(c) for c in rng.choice(n_cols, size=cnt, replace=False))
            col_idx_list.extend(cols)
            row_ptr.append(len(col_idx_list))
        nnz = len(col_idx_list)

        row_ptr_arr = np.array(row_ptr, dtype=np.int64)
        col_idx_arr = np.array(col_idx_list, dtype=np.int64)
        vals = rng.standard_normal(nnz)
        b_mat = rng.standard_normal((n_cols, k))

        y_ref = np.zeros((n_rows, k), dtype=np.float64)
        for r_idx in range(n_rows):
            for p_idx in range(row_ptr[r_idx], row_ptr[r_idx + 1]):
                y_ref[r_idx] += vals[p_idx] * b_mat[col_idx_list[p_idx]]

        y_out = np.zeros((n_rows, k), dtype=np.float64)
        sched4.execute(
            {
                "y": y_out,
                "row_ptr": row_ptr_arr,
                "col_idx": col_idx_arr,
                "vals": vals,
                "b_mat": b_mat,
                "n_rows": n_rows,
                "n_cols": n_cols,
                "nnz": nnz,
                "k": k,
            }
        )
        assert float(np.max(np.abs(y_out - y_ref))) < 1e-13

        # Also verify the reverse order: chunk_ragged first, then stage_gather.
        sched_rev = (
            sched0.chunk_ragged("p", 4, region_name="raw_chunk")
            .stage_gather("dp", "b_mat", into="b_tile", region_name="spmm_tile4")
            .parallelize_disjoint("row")
            .on_region(
                "spmm_tile4",
                lambda s: s.unroll(s.dp).split(s.j, 4),
                strict_soundness=True,
            )
        )
        y_rev = np.zeros((n_rows, k), dtype=np.float64)
        sched_rev.execute(
            {
                "y": y_rev,
                "row_ptr": row_ptr_arr,
                "col_idx": col_idx_arr,
                "vals": vals,
                "b_mat": b_mat,
                "n_rows": n_rows,
                "n_cols": n_cols,
                "nnz": nnz,
                "k": k,
            }
        )
        assert float(np.max(np.abs(y_rev - y_ref))) < 1e-13

        # Verify LoopyBackend convenience bridge on the newly created island!
        outlined, spec = sched2.specialize_region_with_loopy(
            "spmm_chunk4",
            transform_fn=[("split_iname", "j", 4)],
            target="c",
        )
        y_hyb = np.zeros((n_rows, k), dtype=np.float64)
        execute_hybrid_lir_loopy(
            outlined,
            {"spmm_chunk4": spec},
            {
                "y": y_hyb,
                "row_ptr": row_ptr_arr,
                "col_idx": col_idx_arr,
                "vals": vals,
                "b_mat": b_mat,
                "n_rows": n_rows,
                "n_cols": n_cols,
                "nnz": nnz,
                "k": k,
            },
        )
        assert float(np.max(np.abs(y_hyb - y_ref))) < 1e-13


# ---------------------------------------------------------------------------
# 2. Mixed Compute + Indirect Scatter Fission Demo
# ---------------------------------------------------------------------------


class TestMixedComputeFission:
    def test_fission_isolates_affine_island_and_matches_numpy(self) -> None:
        knl = _make_mixed_leaf_scatter_kernel()
        s0 = LIRSchedule(knl)
        assert s0.regions() == ()

        s1 = s0.fission("i", 1, names=("leaf_compute", None))
        regs = s1.regions()
        assert len(regs) == 1
        assert regs[0].name == "leaf_compute"
        assert regs[0].explicit is True
        assert regs[0].outputs == ("tmp",)
        assert set(regs[0].inputs) == {"a", "b", "w"}
        assert regs[0].liftable is True

        s2 = s1.on_region(
            "leaf_compute",
            lambda s: s.split(s.i, 4).vectorize(s.i.inner, 4),
            optimize=True,
        )
        assert verify_lir(s2.kernel) == []

        rng = np.random.default_rng(99)
        n, m = 37, 11
        a = rng.standard_normal(n)
        b = rng.standard_normal(n)
        w = rng.standard_normal(n)
        target_idx = rng.integers(0, m, size=n, dtype=np.int64)

        tmp_ref = w * (a + 2.0 * b)
        out_ref = np.zeros(m, dtype=np.float64)
        np.add.at(out_ref, target_idx, tmp_ref)

        tmp_out = np.zeros(n, dtype=np.float64)
        out = np.zeros(m, dtype=np.float64)
        s2.execute(
            {
                "tmp": tmp_out,
                "out": out,
                "a": a,
                "b": b,
                "w": w,
                "target_idx": target_idx,
                "n": n,
                "m": m,
            }
        )
        assert float(np.max(np.abs(tmp_out - tmp_ref))) < 1e-13
        assert float(np.max(np.abs(out - out_ref))) < 1e-13


# ---------------------------------------------------------------------------
# 3. LIRWhile Hoist-Invariant + Inner on_region Schedule Transform
# ---------------------------------------------------------------------------


class TestLIRWhileHoistAndRegionSchedule:
    def test_hoist_invariant_and_on_region_inside_while(self) -> None:
        knl = _make_damped_jacobi_while_kernel()
        s0 = LIRSchedule(knl)

        s1 = s0.hoist_invariant("relax_while", ["omega", "one_minus_omega"])
        assert s1.history[-1].transform == "hoist_invariant"
        assert s1.history[-1].evidence == "structural-checked"
        # Confirm both LIRLets were hoisted outside the LIRWhile body.
        c_hoisted = s1.emit_c()
        while_pos = c_hoisted.index("/* lir.while: relax_while */")
        assert c_hoisted.index("const double omega = cfg[0LL];") < while_pos
        assert c_hoisted.index("const double one_minus_omega =") < while_pos

        s2 = s1.on_region(
            "relax_step",
            lambda s: s.split(s.i, 4).vectorize(s.i.inner, 4),
            optimize=True,
        )
        assert verify_lir(s2.kernel) == []

        n = 50
        tol = 1.0e-11
        max_iters = 400
        omega_val = 0.8
        grid = np.linspace(0.0, 1.0, n, dtype=np.float64)
        rhs = (1.0 / (n - 1) ** 2) * np.sin(np.pi * grid)
        u_init = np.zeros(n, dtype=np.float64)
        u_init[0] = 0.3
        u_init[-1] = -0.2
        cfg = np.array([omega_val], dtype=np.float64)

        # NumPy reference.
        u_ref = u_init.copy()
        iters_ref = 0
        resid = 1.0e9
        while iters_ref < max_iters and resid > tol:
            u_new = u_ref.copy()
            u_new[1:-1] = (1.0 - omega_val) * u_ref[1:-1] + 0.5 * omega_val * (
                u_ref[:-2] + u_ref[2:] + rhs[1:-1]
            )
            resid = float(np.max(np.abs(u_new[1:-1] - u_ref[1:-1])))
            u_ref = u_new
            iters_ref += 1

        u_out = u_init.copy()
        u_next = u_init.copy()
        iter_out = np.zeros(1, dtype=np.int64)
        s2.execute(
            {
                "u": u_out,
                "u_next": u_next,
                "rhs": rhs,
                "cfg": cfg,
                "iter_out": iter_out,
                "n": n,
                "tol": tol,
                "max_iters": max_iters,
            }
        )
        assert int(iter_out[0]) == iters_ref
        assert float(np.max(np.abs(u_out - u_ref))) < 1e-13

        # Zero-trip safety guard test: max_iters=0 executes cleanly without touching u.
        u_zero = u_init.copy()
        u_next_zero = u_init.copy()
        iter_zero = np.zeros(1, dtype=np.int64)
        s2.execute(
            {
                "u": u_zero,
                "u_next": u_next_zero,
                "rhs": rhs,
                "cfg": cfg,
                "iter_out": iter_zero,
                "n": n,
                "tol": tol,
                "max_iters": 0,
            }
        )
        assert int(iter_zero[0]) == 0
        np.testing.assert_array_equal(u_zero, u_init)


# ---------------------------------------------------------------------------
# 4. Lanky DisjointWriteContract & Waiver Tests
# ---------------------------------------------------------------------------


class TestLankyDisjointnessContracts:
    def test_indirect_scatter_refused_without_contract_and_accepted_with_lanky_fact(
        self,
    ) -> None:
        knl = _make_indirect_scatter_kernel()
        s0 = LIRSchedule(knl)

        # Refused loudly without a contract or waiver!
        with pytest.raises(LIRTransformError, match="not structurally write-disjoint"):
            s0.parallelize_disjoint("i")

        # Real lanky.Fact witness!
        fact = lanky.Fact(
            id="perm_injective_i",
            kind="disjoint-writes",
            statement="forall i != j in Fin[n], perm[i] != perm[j]",
            status=lanky.Status.ASSUMED,
        )
        contract = DisjointWriteContract.from_lanky(
            fact,
            loop_var="i",
            buffers=("out",),
        )
        assert contract.evidence == "Lanky-contract"
        assert contract.witness is fact

        s_contract = s0.parallelize_disjoint("i", contract=contract)
        rec = s_contract.history[-1]
        assert isinstance(rec, LIRTransformRecord)
        assert rec.evidence == "Lanky-contract"
        assert rec.contract is contract
        assert isinstance(s_contract.kernel.body[0], LIRFor)
        assert s_contract.kernel.body[0].parallel is True

        # Real lanky.Claim witness!
        @lanky.claim
        def perm_disjoint_claim(n: lanky.Nat) -> lanky.Prop:  # pragma: no cover
            return n >= 0

        claim_contract = DisjointWriteContract.from_lanky(
            perm_disjoint_claim,
            loop_var="i",
            buffers=("out",),
            kind="lanky-claim",
        )
        s_claim = s0.parallelize_disjoint("i", contract=claim_contract)
        assert s_claim.history[-1].evidence == "Lanky-contract"

        # Certified Lean lanky.Fact upgrades evidence label accurately to "Lean-proved".
        lean_fact = lanky.Fact(
            id="perm_lean_cert",
            kind="disjoint-writes",
            statement="forall i != j, perm[i] != perm[j]",
            status=lanky.Status.CERTIFIED,
            decided_by="lean4",
        )
        lean_contract = DisjointWriteContract.from_lanky(
            lean_fact, loop_var="i", buffers=("out",)
        )
        assert lean_contract.evidence == "Lean-proved"
        s_lean = s0.parallelize_disjoint("i", contract=lean_contract)
        assert s_lean.history[-1].evidence == "Lean-proved"

        # Refuted lanky.Fact is REFUSED loudly!
        bad_fact = lanky.Fact(
            id="bad_perm",
            kind="disjoint-writes",
            statement="perm is injective",
            status=lanky.Status.REFUTED,
        )
        with pytest.raises(LIRTransformError, match="REFUTED"):
            DisjointWriteContract.from_lanky(bad_fact, loop_var="i", buffers=("out",))

        # Explicit waiver is labeled "waived".
        s_waived = s0.parallelize_disjoint(
            "i", waive_reason="host guarantees perm is a bijection"
        )
        assert s_waived.history[-1].evidence == "waived"
        assert s_waived.history[-1].waiver == "host guarantees perm is a bijection"

        # Execute and verify numerical parity < 1e-13.
        rng = np.random.default_rng(5)
        n = 32
        x = rng.standard_normal(n)
        perm = rng.permutation(n).astype(np.int64)
        scale = 2.5
        out_init = rng.standard_normal(n)
        out_ref = out_init.copy()
        out_ref[perm] += scale * x

        out_run = out_init.copy()
        s_contract.execute(
            {"out": out_run, "x": x, "perm": perm, "scale": scale, "n": n}
        )
        assert float(np.max(np.abs(out_run - out_ref))) < 1e-13


# ---------------------------------------------------------------------------
# 5. Planted Soundness Refusal Tests
# ---------------------------------------------------------------------------


class TestPlantedSoundnessRefusals:
    def test_stage_gather_refuses_mutated_array_and_mutated_index(self) -> None:
        n = LIRVar("n", I64)
        i = LIRVar("i", I64)

        # Case A: gathered array `x` is mutated inside the loop.
        mut_arr_knl = LIRKernel(
            name="mut_gather_arr",
            params=(
                LIRParam("x", F64, shape=(n,)),
                LIRParam("idx", I64, shape=(n,), readonly=True),
                LIRParam("n", I64),
            ),
            body=(
                LIRFor(
                    var="i",
                    start=0,
                    stop=n,
                    step=1,
                    body=(
                        LIRStore(
                            "x",
                            (i,),
                            LIRLoad("x", (LIRLoad("idx", (i,), I64),), F64),
                            op="+",
                        ),
                    ),
                ),
            ),
        )
        with pytest.raises(LIRTransformError, match="mutated inside loop"):
            LIRSchedule(mut_arr_knl).stage_gather("i", "x")

        # Case B: index array `idx` is mutated inside the loop.
        mut_idx_knl = LIRKernel(
            name="mut_gather_idx",
            params=(
                LIRParam("y", F64, shape=(n,)),
                LIRParam("x", F64, shape=(n,), readonly=True),
                LIRParam("idx", I64, shape=(n,)),
                LIRParam("n", I64),
            ),
            body=(
                LIRFor(
                    var="i",
                    start=0,
                    stop=n,
                    step=1,
                    body=(
                        LIRStore(
                            "y",
                            (i,),
                            LIRLoad("x", (LIRLoad("idx", (i,), I64),), F64),
                        ),
                        LIRStore("idx", (i,), LIRConst(0, I64)),
                    ),
                ),
            ),
        )
        with pytest.raises(LIRTransformError, match="index buffer"):
            LIRSchedule(mut_idx_knl).stage_gather("i", "x")

    def test_fission_refuses_backward_and_waw_dependences(self) -> None:
        n = LIRVar("n", I64)
        i = LIRVar("i", I64)

        # Backward loop-carried dependence: stmt0 reads a[i-1], stmt1 writes a[i].
        bwd_knl = LIRKernel(
            name="backward_dep",
            params=(
                LIRParam("a", F64, shape=(n,)),
                LIRParam("b", F64, shape=(n,)),
                LIRParam("n", I64),
            ),
            body=(
                LIRFor(
                    var="i",
                    start=1,
                    stop=n,
                    step=1,
                    body=(
                        LIRStore(
                            "b",
                            (i,),
                            LIRLoad(
                                "a",
                                (LIRBinary("-", i, LIRConst(1, I64), I64),),
                                F64,
                            ),
                        ),
                        LIRStore("a", (i,), LIRConst(2.0, F64), op="+"),
                    ),
                ),
            ),
        )
        with pytest.raises(LIRTransformError, match="backward dependence"):
            LIRSchedule(bwd_knl).fission("i", 1)

        # WAW dependence: both halves write `a`.
        waw_knl = LIRKernel(
            name="waw_dep",
            params=(
                LIRParam("a", F64, shape=(n,)),
                LIRParam("idx", I64, shape=(n,), readonly=True),
                LIRParam("n", I64),
            ),
            body=(
                LIRFor(
                    var="i",
                    start=0,
                    stop=n,
                    step=1,
                    body=(
                        LIRStore("a", (i,), LIRConst(1.0, F64)),
                        LIRStore(
                            "a",
                            (LIRLoad("idx", (i,), I64),),
                            LIRConst(2.0, F64),
                            op="+",
                        ),
                    ),
                ),
            ),
        )
        with pytest.raises(LIRTransformError, match="output \\(WAW\\) dependence"):
            LIRSchedule(waw_knl).fission("i", 1)

    def test_hoist_invariant_refuses_mutated_and_loop_variant_vars(self) -> None:
        n = LIRVar("n", I64)
        i = LIRVar("i", I64)
        knl = LIRKernel(
            name="non_invariant",
            params=(
                LIRParam("a", F64, shape=(n,)),
                LIRParam("n", I64),
            ),
            body=(
                LIRAlloc("acc", F64, shape=(), init=LIRConst(0.0, F64)),
                LIRFor(
                    var="i",
                    start=0,
                    stop=n,
                    step=1,
                    body=(
                        LIRLet("from_mut_buf", LIRLoad("a", (LIRConst(0, I64),), F64)),
                        LIRLet("from_mut_scalar", LIRVar("acc", F64)),
                        LIRLet("from_iv", LIRBinary("+", i, LIRConst(1, I64), I64)),
                        LIRStore("a", (i,), LIRVar("from_mut_buf", F64), op="+"),
                        LIRStore(
                            "acc",
                            (),
                            LIRVar("from_mut_scalar", F64),
                            address_space=AddressSpace.PRIVATE,
                            op="+",
                        ),
                        LIRStore("a", (LIRConst(0, I64),), LIRConst(1.0, F64), op="+"),
                    ),
                ),
            ),
        )
        s = LIRSchedule(knl)
        with pytest.raises(LIRTransformError, match="buffer\\(s\\) mutated"):
            s.hoist_invariant("i", "from_mut_buf")
        with pytest.raises(LIRTransformError, match="scalar\\(s\\) mutated"):
            s.hoist_invariant("i", "from_mut_scalar")
        with pytest.raises(LIRTransformError, match="loop induction var"):
            s.hoist_invariant("i", "from_iv")

    def test_parallelize_disjoint_refuses_loop_carried_and_scalar_races(self) -> None:
        n = LIRVar("n", I64)
        i = LIRVar("i", I64)

        # Loop-carried RAW dependence: y[i] = y[i-1] + 1.0.
        carried = LIRKernel(
            name="carried_dep",
            params=(LIRParam("y", F64, shape=(n,)), LIRParam("n", I64)),
            body=(
                LIRFor(
                    var="i",
                    start=1,
                    stop=n,
                    step=1,
                    body=(
                        LIRStore(
                            "y",
                            (i,),
                            LIRBinary(
                                "+",
                                LIRLoad(
                                    "y",
                                    (LIRBinary("-", i, LIRConst(1, I64), I64),),
                                    F64,
                                ),
                                LIRConst(1.0, F64),
                                F64,
                            ),
                        ),
                    ),
                ),
            ),
        )
        with pytest.raises(LIRTransformError, match="cross-iteration read-write"):
            LIRSchedule(carried).parallelize_disjoint("i")

        # Enclosing scalar alloc race.
        scalar_race = LIRKernel(
            name="scalar_race",
            params=(LIRParam("x", F64, shape=(n,), readonly=True), LIRParam("n", I64)),
            body=(
                LIRAlloc("s", F64, shape=(), init=LIRConst(0.0, F64)),
                LIRFor(
                    var="i",
                    start=0,
                    stop=n,
                    step=1,
                    body=(
                        LIRStore(
                            "s",
                            (),
                            LIRLoad("x", (i,), F64),
                            address_space=AddressSpace.PRIVATE,
                            op="+",
                        ),
                    ),
                ),
            ),
        )
        with pytest.raises(LIRTransformError, match="enclosing scalar allocation"):
            LIRSchedule(scalar_race).parallelize_disjoint("i")

    def test_lift_region_refuses_unsupported_constructs_clearly(self) -> None:
        n = LIRVar("n", I64)
        i = LIRVar("i", I64)

        # Non-unit step loop -> LIRLiftError pointing to pure-LIR or Loopy paths.
        strided = LIRKernel(
            name="strided",
            params=(LIRParam("y", F64, shape=(n,)), LIRParam("n", I64)),
            body=(
                LIRFor(
                    var="i",
                    start=0,
                    stop=n,
                    step=2,
                    body=(LIRStore("y", (i,), LIRConst(1.0, F64)),),
                ),
            ),
        )
        with pytest.raises(
            LIRLiftError, match="optimize_lir|specialize_region_with_loopy"
        ):
            lift_region_to_schedule(strided)

        # Atomic store -> LIRLiftError.
        atomic_knl = LIRKernel(
            name="atomic_reg",
            params=(LIRParam("y", F64, shape=(n,)), LIRParam("n", I64)),
            body=(
                LIRFor(
                    var="i",
                    start=0,
                    stop=n,
                    step=1,
                    body=(LIRAtomic("add", "y", (i,), LIRConst(1.0, F64)),),
                ),
            ),
        )
        with pytest.raises(
            LIRLiftError, match="optimize_lir|specialize_region_with_loopy"
        ):
            lift_region_to_schedule(atomic_knl)


# ---------------------------------------------------------------------------
# 6. Bidirectional Lifting Breadth (GEMM tile, 2D stencil, outline=True) & Zero-Loopy
# ---------------------------------------------------------------------------


class TestBidirectionalLiftingAndZeroLoopyIsolation:
    def test_lift_gemm_tile_and_outline_region_parity(self) -> None:
        """Lifts canonical GEMM LIRAffineRegion -> tile + interchange -> <1e-13."""
        m = LIRVar("m", I64)
        n = LIRVar("n", I64)
        k = LIRVar("k", I64)
        i = LIRVar("i", I64)
        j = LIRVar("j", I64)
        r = LIRVar("r", I64)

        gemm = LIRKernel(
            name="wrapped_gemm",
            params=(
                LIRParam("c", F64, shape=(m, n)),
                LIRParam("a", F64, shape=(m, k), readonly=True),
                LIRParam("b", F64, shape=(k, n), readonly=True),
                LIRParam("m", I64),
                LIRParam("n", I64),
                LIRParam("k", I64),
            ),
            body=(
                LIRAffineRegion(
                    name="gemm_core",
                    body=(
                        LIRFor(
                            var="i",
                            start=0,
                            stop=m,
                            step=1,
                            body=(
                                LIRFor(
                                    var="j",
                                    start=0,
                                    stop=n,
                                    step=1,
                                    body=(
                                        LIRAlloc(
                                            "acc",
                                            F64,
                                            shape=(),
                                            init=LIRConst(0.0, F64),
                                        ),
                                        LIRFor(
                                            var="r",
                                            start=0,
                                            stop=k,
                                            step=1,
                                            body=(
                                                LIRStore(
                                                    "acc",
                                                    (),
                                                    LIRBinary(
                                                        "*",
                                                        LIRLoad("a", (i, r), F64),
                                                        LIRLoad("b", (r, j), F64),
                                                        F64,
                                                    ),
                                                    address_space=AddressSpace.PRIVATE,
                                                    op="+",
                                                ),
                                            ),
                                        ),
                                        LIRStore("c", (i, j), LIRVar("acc", F64)),
                                    ),
                                ),
                            ),
                        ),
                    ),
                    inputs=("a", "b"),
                    outputs=("c",),
                    params=("m", "n", "k"),
                ),
            ),
        )

        # Inline splice + tile + unroll.
        s_inline = LIRSchedule(gemm).on_region(
            "gemm_core",
            lambda s: s.tile(s.i, s.j, 4, 4).unroll(s.i.inner),
            optimize=True,
        )
        # Outlined LIRKernelCall mode.
        s_outlined = LIRSchedule(gemm).on_region(
            "gemm_core",
            lambda s: s.tile(s.i, s.j, 4, 4),
            optimize=True,
            outline=True,
        )
        assert len(s_outlined.callees) == 1
        assert "static void gemm_core(" in s_outlined.emit_c()

        rng = np.random.default_rng(17)
        mv, nv, kv = 12, 16, 10
        a_arr = rng.standard_normal((mv, kv))
        b_arr = rng.standard_normal((kv, nv))
        c_ref = a_arr @ b_arr

        for sched in (s_inline, s_outlined):
            c_out = np.zeros((mv, nv), dtype=np.float64)
            sched.execute(
                {"c": c_out, "a": a_arr, "b": b_arr, "m": mv, "n": nv, "k": kv}
            )
            assert float(np.max(np.abs(c_out - c_ref))) < 1e-13

    def test_lift_2d_stencil_tile_and_interchange_parity(self) -> None:
        """Lifts a 2D 5-point stencil region -> tile + interchange -> <1e-13."""
        nx = LIRVar("nx", I64)
        ny = LIRVar("ny", I64)
        i = LIRVar("i", I64)
        j = LIRVar("j", I64)
        one = LIRConst(1, I64)

        stencil_2d = LIRKernel(
            name="stencil_2d_host",
            params=(
                LIRParam("out", F64, shape=(nx, ny)),
                LIRParam("u", F64, shape=(nx, ny), readonly=True),
                LIRParam("nx", I64),
                LIRParam("ny", I64),
            ),
            body=(
                LIRAffineRegion(
                    name="laplacian_2d",
                    body=(
                        LIRFor(
                            var="i",
                            start=1,
                            stop=LIRBinary("-", nx, one, I64),
                            step=1,
                            body=(
                                LIRFor(
                                    var="j",
                                    start=1,
                                    stop=LIRBinary("-", ny, one, I64),
                                    step=1,
                                    body=(
                                        LIRStore(
                                            "out",
                                            (i, j),
                                            LIRBinary(
                                                "*",
                                                LIRConst(0.25, F64),
                                                LIRBinary(
                                                    "+",
                                                    LIRBinary(
                                                        "+",
                                                        LIRLoad(
                                                            "u",
                                                            (
                                                                LIRBinary(
                                                                    "-", i, one, I64
                                                                ),
                                                                j,
                                                            ),
                                                            F64,
                                                        ),
                                                        LIRLoad(
                                                            "u",
                                                            (
                                                                LIRBinary(
                                                                    "+", i, one, I64
                                                                ),
                                                                j,
                                                            ),
                                                            F64,
                                                        ),
                                                        F64,
                                                    ),
                                                    LIRBinary(
                                                        "+",
                                                        LIRLoad(
                                                            "u",
                                                            (
                                                                i,
                                                                LIRBinary(
                                                                    "-", j, one, I64
                                                                ),
                                                            ),
                                                            F64,
                                                        ),
                                                        LIRLoad(
                                                            "u",
                                                            (
                                                                i,
                                                                LIRBinary(
                                                                    "+", j, one, I64
                                                                ),
                                                            ),
                                                            F64,
                                                        ),
                                                        F64,
                                                    ),
                                                    F64,
                                                ),
                                                F64,
                                            ),
                                        ),
                                    ),
                                ),
                            ),
                        ),
                    ),
                    inputs=("u",),
                    outputs=("out",),
                    params=("nx", "ny"),
                ),
            ),
        )

        sched = LIRSchedule(stencil_2d).on_region(
            "laplacian_2d",
            lambda s: s.tile(s.i, s.j, 4, 4).interchange(s.j.outer, s.i.outer),
            strict_soundness=True,
        )
        rng = np.random.default_rng(2025)
        nx_v, ny_v = 18, 22
        u_arr = rng.standard_normal((nx_v, ny_v))
        out_ref = np.zeros_like(u_arr)
        out_ref[1:-1, 1:-1] = 0.25 * (
            u_arr[:-2, 1:-1] + u_arr[2:, 1:-1] + u_arr[1:-1, :-2] + u_arr[1:-1, 2:]
        )
        out_run = np.zeros_like(u_arr)
        sched.execute({"out": out_run, "u": u_arr, "nx": nx_v, "ny": ny_v})
        assert float(np.max(np.abs(out_run - out_ref))) < 1e-13

    def test_public_exports_from_loopty_and_loopty_ir(self) -> None:
        assert loopty.LIRSchedule is LIRSchedule
        assert loopty.DisjointWriteContract is DisjointWriteContract
        assert loopty.lift_region_to_schedule is lift_region_to_schedule
        assert loopty.ir.LIRSchedule is LIRSchedule
        assert loopty.ir.lir_schedule.LIRSchedule is LIRSchedule

    def test_static_ast_zero_loopy_in_lir_schedule(self) -> None:
        """src/loopty/ir/lir_schedule/ must have ZERO loopy imports."""
        pkg = REPO_SRC / "loopty/ir/lir_schedule"
        paths = sorted(pkg.rglob("*.py"))
        assert paths, "Expected lir_schedule package files"
        for path in paths:
            rel = path.relative_to(REPO_SRC)
            tree = ast.parse(path.read_bytes())
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert not alias.name.startswith("loopy"), (
                            f"Forbidden loopy import in {rel}:{node.lineno}: "
                            f"{alias.name}"
                        )
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    assert not mod.startswith("loopy"), (
                        f"Forbidden loopy import in {rel}:{node.lineno}: {mod}"
                    )

    def test_subprocess_zero_loopy_isolation_for_lir_schedule(self) -> None:
        """Pure-LIR LIRSchedule runs end-to-end with sys.modules['loopy'] = None."""
        probe = """
import sys
sys.modules["loopy"] = None  # Hard-block any attempt to import loopy

import numpy as np
import loopty
from loopty.ir import DisjointWriteContract, LIRSchedule
from loopty.ir.lir import (
    F64, I64, LIRBinary, LIRConst, LIRFor, LIRKernel, LIRLet,
    LIRLoad, LIRParam, LIRStore, LIRVar, verify_lir,
)

assert loopty.LIRSchedule is LIRSchedule

n = LIRVar("n", I64)
i = LIRVar("i", I64)
knl = LIRKernel(
    name="zero_loopy_gather_demo",
    params=(
        LIRParam("y", F64, shape=(n,)),
        LIRParam("x", F64, shape=(n,), readonly=True),
        LIRParam("idx", I64, shape=(n,), readonly=True),
        LIRParam("scale", F64),
        LIRParam("n", I64),
    ),
    body=(
        LIRFor(
            var="i", start=0, stop=n, step=1,
            body=(
                LIRLet(
                    "s2",
                    LIRBinary("*", LIRVar("scale", F64), LIRConst(2.0, F64), F64),
                ),
                LIRStore(
                    "y", (i,),
                    LIRBinary(
                        "*",
                        LIRVar("s2", F64),
                        LIRLoad("x", (LIRLoad("idx", (i,), I64),), F64),
                        F64,
                    ),
                ),
            ),
        ),
    ),
)

sched = (
    LIRSchedule(knl)
    .hoist_invariant("i", "s2")
    .stage_gather("i", "x", into="x_buf")
    .chunk_ragged("i", 4, region_name="vec4_tile")
    .optimize_lir()
)
assert verify_lir(sched.kernel) == []
explicit_regs = [r for r in sched.regions() if r.explicit]
assert len(explicit_regs) == 1
assert explicit_regs[0].name == "vec4_tile"
c_src = sched.emit_c()
assert "void zero_loopy_gather_demo(" in c_src
spec = sched.to_aot_spec()
assert spec.source is sched.kernel

x = np.arange(10, dtype=np.float64) + 1.0
idx = np.array([9, 0, 8, 1, 7, 2, 6, 3, 5, 4], dtype=np.int64)
y = np.zeros(10, dtype=np.float64)
sched.execute({"y": y, "x": x, "idx": idx, "scale": 1.5, "n": 10})
np.testing.assert_allclose(y, 3.0 * x[idx], atol=1e-13)
assert sys.modules["loopy"] is None
"""
        subprocess.run([sys.executable, "-c", probe], check=True)
