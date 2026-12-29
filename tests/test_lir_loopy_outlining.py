# SPDX-License-Identifier: MIT
"""Tests for LIR scf-style superset and affine-region outlining to LoopyBackend."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from loopty.backends.lir_emitters import (
    emit_cuda,
    emit_opencl,
    emit_wasm_c,
    emit_wasm_wat,
)
from loopty.backends.loopy_outline import (
    LOOPY_CAPS,
    HybridExecutionResult,
    LoopyBackend,
    OutlinedLIRProgram,
    SpecializedLoopyRegion,
    execute_hybrid_lir_loopy,
    execute_lir_c,
    find_affine_regions,
    lir_to_loopy,
    outline_affine_region,
    outline_affine_regions,
    register_loopy_backend,
    specialize_region_with_loopy,
)
from loopty.backends.protocol import Backend, BackendRegistry
from loopty.ir.lir import (
    BOOL,
    F64,
    I64,
    AddressSpace,
    LIRAffineRegion,
    LIRAlloc,
    LIRBarrier,
    LIRBinary,
    LIRCall,
    LIRCallStmt,
    LIRConst,
    LIRFor,
    LIRIf,
    LIRKernel,
    LIRKernelCall,
    LIRLet,
    LIRLoad,
    LIRParam,
    LIRStore,
    LIRVar,
    LIRWhile,
    emit_c,
    is_affine_expr,
    is_affine_region,
    verify_lir,
)

REPO_SRC = Path(__file__).resolve().parents[1] / "src"


# ---------------------------------------------------------------------------
# Helpers: Realistic Non-Affine Enclosing LIR Kernels with Affine Inner Loops
# ---------------------------------------------------------------------------


def _make_bsr_spmv_kernel(*, explicit_region: bool = False) -> LIRKernel:
    """Block-CSR SpMV: non-affine CSR outer loop + strictly affine BSxBS tile."""
    n_rows = LIRVar("n_rows", I64)
    nnz = LIRVar("nnz", I64)
    n_cols = LIRVar("n_cols", I64)
    bs = LIRVar("bs", I64)
    row = LIRVar("row", I64)
    p = LIRVar("p", I64)
    col = LIRVar("col", I64)
    bi = LIRVar("bi", I64)
    bj = LIRVar("bj", I64)
    acc = LIRVar("acc", F64)

    dense_tile_loop = LIRFor(
        var="bi",
        start=0,
        stop=bs,
        step=1,
        body=(
            LIRAlloc("acc", F64, shape=(), init=LIRConst(0.0, F64)),
            LIRFor(
                var="bj",
                start=0,
                stop=bs,
                step=1,
                body=(
                    LIRStore(
                        buffer="acc",
                        indices=(),
                        value=LIRBinary(
                            "*",
                            LIRLoad("vals", (p, bi, bj), F64),
                            LIRLoad("x", (col, bj), F64),
                            F64,
                        ),
                        address_space=AddressSpace.PRIVATE,
                        op="+",
                    ),
                ),
            ),
            LIRStore(
                buffer="y",
                indices=(row, bi),
                value=acc,
                address_space=AddressSpace.GLOBAL,
                op="+",
            ),
        ),
    )

    inner_stmt = (
        LIRAffineRegion(
            name="bsr_dense_tile",
            body=(dense_tile_loop,),
            inputs=("vals", "x"),
            outputs=("y",),
            params=("bs", "row", "p", "col"),
        )
        if explicit_region
        else dense_tile_loop
    )

    return LIRKernel(
        name="bsr_spmv",
        params=(
            LIRParam("y", F64, shape=(n_rows, bs)),
            LIRParam(
                "row_ptr",
                I64,
                shape=(LIRBinary("+", n_rows, LIRConst(1, I64), I64),),
                readonly=True,
            ),
            LIRParam("col_idx", I64, shape=(nnz,), readonly=True),
            LIRParam("vals", F64, shape=(nnz, bs, bs), readonly=True),
            LIRParam("x", F64, shape=(n_cols, bs), readonly=True),
            LIRParam("n_rows", I64),
            LIRParam("nnz", I64),
            LIRParam("n_cols", I64),
            LIRParam("bs", I64),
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
                            LIRLet("col", LIRLoad("col_idx", (p,), I64)),
                            inner_stmt,
                        ),
                    ),
                ),
            ),
        ),
    )


def _make_jacobi_while_kernel() -> LIRKernel:
    """Iterative 1D Poisson Jacobi solver: LIRWhile + affine inner stencil."""
    n = LIRVar("n", I64)
    tol = LIRVar("tol", F64)
    max_iters = LIRVar("max_iters", I64)
    i = LIRVar("i", I64)
    resid = LIRVar("resid", F64)
    iters = LIRVar("iters", I64)

    stencil_update = LIRFor(
        var="i",
        start=1,
        stop=LIRBinary("-", n, LIRConst(1, I64), I64),
        step=1,
        body=(
            LIRStore(
                buffer="u_next",
                indices=(i,),
                value=LIRBinary(
                    "*",
                    LIRConst(0.5, F64),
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
            ),
        ),
    )

    copy_back_and_resid = LIRFor(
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
        name="jacobi_1d_while",
        params=(
            LIRParam("u", F64, shape=(n,)),
            LIRParam("u_next", F64, shape=(n,)),
            LIRParam("rhs", F64, shape=(n,), readonly=True),
            LIRParam("iter_out", I64, shape=(1,)),
            LIRParam("n", I64),
            LIRParam("tol", F64),
            LIRParam("max_iters", I64),
        ),
        body=(
            LIRAlloc("resid", F64, shape=(), init=LIRConst(1.0e9, F64)),
            LIRAlloc("iters", I64, shape=(), init=LIRConst(0, I64)),
            LIRWhile(
                name="jacobi_converge",
                cond=LIRBinary(">", resid, tol, BOOL),
                max_iters=max_iters,
                body=(
                    stencil_update,
                    LIRStore(
                        "resid",
                        (),
                        LIRConst(0.0, F64),
                        address_space=AddressSpace.PRIVATE,
                    ),
                    copy_back_and_resid,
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


def _make_stack_walk_tile_gemm_kernel() -> LIRKernel:
    """Adaptive stack-pop LIRWhile dispatching affine batched dense tile GEMMs."""
    n_nodes = LIRVar("n_nodes", I64)
    m = LIRVar("m", I64)
    sp = LIRVar("sp", I64)
    node = LIRVar("node", I64)
    i = LIRVar("i", I64)
    j = LIRVar("j", I64)
    k = LIRVar("k", I64)
    left_c = LIRVar("left_c", I64)
    right_c = LIRVar("right_c", I64)

    tile_gemm = LIRAffineRegion(
        name="leaf_tile_gemm",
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
                        stop=m,
                        step=1,
                        body=(
                            LIRAlloc("s", F64, shape=(), init=LIRConst(0.0, F64)),
                            LIRFor(
                                var="k",
                                start=0,
                                stop=m,
                                step=1,
                                body=(
                                    LIRStore(
                                        "s",
                                        (),
                                        LIRBinary(
                                            "*",
                                            LIRLoad("a_tiles", (node, i, k), F64),
                                            LIRLoad("b_tiles", (node, k, j), F64),
                                            F64,
                                        ),
                                        address_space=AddressSpace.PRIVATE,
                                        op="+",
                                    ),
                                ),
                            ),
                            LIRStore(
                                "c_accum",
                                (i, j),
                                LIRVar("s", F64),
                                op="+",
                            ),
                        ),
                    ),
                ),
            ),
        ),
        inputs=("a_tiles", "b_tiles"),
        outputs=("c_accum",),
        params=("node", "m"),
    )

    return LIRKernel(
        name="adaptive_tree_gemm",
        params=(
            LIRParam("c_accum", F64, shape=(m, m)),
            LIRParam("a_tiles", F64, shape=(n_nodes, m, m), readonly=True),
            LIRParam("b_tiles", F64, shape=(n_nodes, m, m), readonly=True),
            LIRParam("left_child", I64, shape=(n_nodes,), readonly=True),
            LIRParam("right_child", I64, shape=(n_nodes,), readonly=True),
            LIRParam("is_leaf", I64, shape=(n_nodes,), readonly=True),
            LIRParam("n_nodes", I64),
            LIRParam("m", I64),
        ),
        body=(
            LIRAlloc("stack", I64, shape=(LIRConst(64, I64),)),
            LIRAlloc("sp", I64, shape=(), init=LIRConst(1, I64)),
            LIRStore(
                "stack",
                (LIRConst(0, I64),),
                LIRConst(0, I64),
                address_space=AddressSpace.PRIVATE,
            ),
            LIRWhile(
                name="tree_dfs",
                cond=LIRBinary(">", sp, LIRConst(0, I64), BOOL),
                max_iters=LIRBinary("*", n_nodes, LIRConst(4, I64), I64),
                body=(
                    LIRStore(
                        "sp",
                        (),
                        LIRConst(1, I64),
                        address_space=AddressSpace.PRIVATE,
                        op="-",
                    ),
                    LIRLet(
                        "node",
                        LIRLoad("stack", (sp,), I64, AddressSpace.PRIVATE),
                    ),
                    LIRIf(
                        cond=LIRBinary(
                            "==",
                            LIRLoad("is_leaf", (node,), I64),
                            LIRConst(1, I64),
                            BOOL,
                        ),
                        then_body=(tile_gemm,),
                        else_body=(
                            LIRLet("left_c", LIRLoad("left_child", (node,), I64)),
                            LIRLet("right_c", LIRLoad("right_child", (node,), I64)),
                            LIRIf(
                                cond=LIRBinary(">=", left_c, LIRConst(0, I64), BOOL),
                                then_body=(
                                    LIRStore(
                                        "stack",
                                        (sp,),
                                        left_c,
                                        address_space=AddressSpace.PRIVATE,
                                    ),
                                    LIRStore(
                                        "sp",
                                        (),
                                        LIRConst(1, I64),
                                        address_space=AddressSpace.PRIVATE,
                                        op="+",
                                    ),
                                ),
                            ),
                            LIRIf(
                                cond=LIRBinary(">=", right_c, LIRConst(0, I64), BOOL),
                                then_body=(
                                    LIRStore(
                                        "stack",
                                        (sp,),
                                        right_c,
                                        address_space=AddressSpace.PRIVATE,
                                    ),
                                    LIRStore(
                                        "sp",
                                        (),
                                        LIRConst(1, I64),
                                        address_space=AddressSpace.PRIVATE,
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


# ---------------------------------------------------------------------------
# 1. LIRWhile, LIRKernelCall & LIRAffineRegion Verification + C99 Execution
# ---------------------------------------------------------------------------


class TestLIRSupersetConstructs:
    def test_verify_lir_accepts_while_call_and_affine_region(self) -> None:
        assert LIRCallStmt is LIRKernelCall
        assert verify_lir(_make_bsr_spmv_kernel(explicit_region=True)) == []
        assert verify_lir(_make_jacobi_while_kernel()) == []
        assert verify_lir(_make_stack_walk_tile_gemm_kernel()) == []

    def test_verify_lir_rejects_invalid_while_call_and_region(self) -> None:
        n = LIRVar("n", I64)
        bad_while = LIRKernel(
            name="bad_while",
            params=(LIRParam("n", I64),),
            body=(
                LIRWhile(
                    cond=n,  # Not BOOL
                    max_iters=LIRConst(-1, I64),  # Negative max_iters
                    name="123invalid",
                    body=(LIRBarrier(AddressSpace.SHARED),),  # Divergent barrier
                ),
            ),
        )
        errs = verify_lir(bad_while)
        assert any("invalid loop name" in e for e in errs)
        assert any("condition must be bool" in e for e in errs)
        assert any("max_iters must be non-negative" in e for e in errs)
        assert any("barrier inside non-uniform" in e for e in errs)

        bad_call = LIRKernel(
            name="bad_call",
            params=(LIRParam("x", F64, shape=(n,), readonly=True), LIRParam("n", I64)),
            body=(
                LIRKernelCall(
                    callee="9bad",
                    args=("missing_buf", LIRVar("n", I64)),
                    result="fresh_res",
                    result_dtype=None,
                ),
                LIRAffineRegion(
                    name="bad_reg",
                    inputs=("missing_in",),
                    outputs=("x",),  # readonly buffer cannot be output
                    params=("missing_param",),
                    body=(),
                ),
            ),
        )
        errs2 = verify_lir(bad_call)
        assert any("invalid callee name" in e for e in errs2)
        assert any("undefined buffer/variable 'missing_buf'" in e for e in errs2)
        assert any("result_dtype is required" in e for e in errs2)
        assert any("output buffer 'x' is read-only" in e for e in errs2)
        assert any("scalar parameter 'missing_param'" in e for e in errs2)

    def test_lir_while_and_kernel_call_c99_execution(self) -> None:
        """LIRWhile + LIRKernelCall returning scalar compiles under -Werror and runs."""
        n = LIRVar("n", I64)
        i = LIRVar("i", I64)
        step_helper = LIRKernel(
            name="scale_step",
            params=(
                LIRParam("arr", F64, shape=(n,)),
                LIRParam("n", I64),
                LIRParam("factor", F64),
            ),
            body=(
                LIRFor(
                    var="i",
                    start=0,
                    stop=n,
                    step=1,
                    body=(
                        LIRStore(
                            "arr",
                            (i,),
                            LIRVar("factor", F64),
                            op="*",
                        ),
                    ),
                ),
            ),
        )
        driver = LIRKernel(
            name="halve_until_small",
            params=(
                LIRParam("arr", F64, shape=(n,)),
                LIRParam("count_out", I64, shape=(1,)),
                LIRParam("n", I64),
            ),
            body=(
                LIRAlloc("steps", I64, shape=(), init=LIRConst(0, I64)),
                LIRWhile(
                    name="shrink_loop",
                    cond=LIRBinary(
                        ">",
                        LIRLoad("arr", (LIRConst(0, I64),), F64),
                        LIRConst(1.0, F64),
                        BOOL,
                    ),
                    max_iters=100,
                    body=(
                        LIRKernelCall(
                            callee="scale_step",
                            args=("arr", n, LIRConst(0.5, F64)),
                            is_outlined_region=True,
                        ),
                        LIRStore(
                            "steps",
                            (),
                            LIRConst(1, I64),
                            address_space=AddressSpace.PRIVATE,
                            op="+",
                        ),
                    ),
                ),
                LIRStore("count_out", (LIRConst(0, I64),), LIRVar("steps", I64)),
            ),
        )
        assert verify_lir(step_helper) == []
        assert verify_lir(driver) == []

        arr = np.array([16.0, 32.0, 64.0, 8.0], dtype=np.float64)
        count_out = np.zeros(1, dtype=np.int64)
        outputs, c_src = execute_lir_c(
            driver,
            {"arr": arr, "count_out": count_out, "n": 4},
            callees=(step_helper,),
        )
        assert "/* lir.while: shrink_loop */" in c_src
        assert "/* lir.outlined_call: scale_step */" in c_src
        assert int(outputs["count_out"][0]) == 4
        np.testing.assert_allclose(outputs["arr"], [1.0, 2.0, 4.0, 0.5], atol=1e-15)

    def test_multitarget_emitters_handle_while_and_affine_region(self) -> None:
        n = LIRVar("n", I64)
        i = LIRVar("i", I64)
        knl = LIRKernel(
            name="while_and_region",
            params=(
                LIRParam("y", F64, shape=(n,)),
                LIRParam("n", I64),
            ),
            body=(
                LIRAlloc("k", I64, shape=(), init=LIRConst(0, I64)),
                LIRWhile(
                    cond=LIRBinary("<", LIRVar("k", I64), LIRConst(3, I64), BOOL),
                    max_iters=10,
                    body=(
                        LIRAffineRegion(
                            name="inc_region",
                            body=(
                                LIRFor(
                                    var="i",
                                    start=0,
                                    stop=n,
                                    step=1,
                                    body=(
                                        LIRStore("y", (i,), LIRConst(1.0, F64), op="+"),
                                    ),
                                ),
                            ),
                            outputs=("y",),
                            params=("n",),
                        ),
                        LIRStore(
                            "k",
                            (),
                            LIRConst(1, I64),
                            address_space=AddressSpace.PRIVATE,
                            op="+",
                        ),
                    ),
                ),
            ),
        )
        assert "for (long __while_iter_" in emit_opencl(knl)
        assert "for (int64_t __while_iter_" in emit_cuda(knl)
        assert "for (int64_t __while_iter_" in emit_wasm_c(knl)
        assert "(loop $while_" in emit_wasm_wat(knl)


# ---------------------------------------------------------------------------
# 2. Automatic Affine Region Detection & Non-Affine Rejection
# ---------------------------------------------------------------------------


class TestAffineRegionDetection:
    def test_is_affine_expr_accepts_quasi_affine_and_rejects_nonlinear_indirect(
        self,
    ) -> None:
        i = LIRVar("i", I64)
        j = LIRVar("j", I64)
        n = LIRVar("n", I64)
        avars = {"i", "j", "n"}

        lin = LIRBinary(
            "+", LIRBinary("*", LIRConst(3, I64), i, I64), LIRConst(1, I64), I64
        )
        assert is_affine_expr(lin, avars)
        assert is_affine_expr(LIRBinary("//", i, LIRConst(4, I64), I64), avars)
        assert is_affine_expr(LIRBinary("%", i, LIRConst(4, I64), I64), avars)
        assert is_affine_expr(LIRBinary("min", i, n, I64), avars, allow_piecewise=True)

        # Reject non-linear i * j, non-constant divisor, and indirect LIRLoad.
        assert not is_affine_expr(LIRBinary("*", i, j, I64), avars)
        assert not is_affine_expr(LIRBinary("//", i, n, I64), avars)
        assert not is_affine_expr(LIRLoad("idx", (i,), I64), avars)

    def test_find_affine_regions_rejects_indirect_and_while_loops(self) -> None:
        n = LIRVar("n", I64)
        i = LIRVar("i", I64)

        # Pure indirect gather y[i] = x[idx[i]] -> 0 affine regions.
        gather = LIRKernel(
            name="indirect_gather",
            params=(
                LIRParam("y", F64, shape=(n,)),
                LIRParam("x", F64, shape=(n,), readonly=True),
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
                            "y",
                            (i,),
                            LIRLoad("x", (LIRLoad("idx", (i,), I64),), F64),
                        ),
                    ),
                ),
            ),
        )
        assert not is_affine_region(gather.body, affine_vars={"n"})
        assert find_affine_regions(gather) == []

        # Indirect via LIRLet: c = idx[i]; y[i] = x[c] -> also rejected!
        gather_let = LIRKernel(
            name="indirect_gather_let",
            params=gather.params,
            body=(
                LIRFor(
                    var="i",
                    start=0,
                    stop=n,
                    step=1,
                    body=(
                        LIRLet("c", LIRLoad("idx", (i,), I64)),
                        LIRStore("y", (i,), LIRLoad("x", (LIRVar("c", I64),), F64)),
                    ),
                ),
            ),
        )
        assert not is_affine_region(gather_let.body, affine_vars={"n"})
        assert find_affine_regions(gather_let) == []

    def test_find_affine_regions_discovers_inner_affine_in_csr_and_while(self) -> None:
        # Automatic discovery inside non-affine Block-CSR kernel.
        bsr = _make_bsr_spmv_kernel(explicit_region=False)
        cands = find_affine_regions(bsr)
        assert len(cands) == 1
        c = cands[0]
        assert not c.explicit
        assert c.loop_vars == ("bi", "bj")
        assert c.outputs == ("y",)
        assert c.inputs == ("vals", "x")
        assert set(c.scalar_params) >= {"bs", "row", "p", "col"}

        # Automatic discovery inside LIRWhile Jacobi solver:
        # Finds stencil_update (pure affine), rejects outer LIRWhile and
        # copy_back_and_resid (which mutates outer scalar alloc `resid` and has
        # data-dependent LIRIf!).
        jacobi = _make_jacobi_while_kernel()
        j_cands = find_affine_regions(jacobi)
        assert len(j_cands) == 1
        assert j_cands[0].outputs == ("u_next",)
        assert j_cands[0].inputs == ("u", "rhs")
        assert j_cands[0].loop_vars == ("i",)

        # Explicit LIRAffineRegion inside adaptive stack-pop LIRWhile.
        tree = _make_stack_walk_tile_gemm_kernel()
        t_cands = find_affine_regions(tree)
        assert len(t_cands) == 1
        assert t_cands[0].explicit is True
        assert t_cands[0].region_id == "leaf_tile_gemm"
        assert t_cands[0].loop_vars == ("i", "j", "k")


# ---------------------------------------------------------------------------
# 3. Outlining, Loopy Specialization & End-to-End Hybrid Numerical Parity
# ---------------------------------------------------------------------------


class TestOutliningAndLoopySpecialization:
    def test_bsr_spmv_hybrid_lir_loopy_parity(self) -> None:
        """Non-affine BSR CSR host in LIR + loopy-specialized dense tile -> <1e-12."""
        rng = np.random.default_rng(42)
        n_rows, n_cols, bs = 12, 10, 8
        row_ptr = [0]
        col_idx_list: list[int] = []
        for _ in range(n_rows):
            k_nnz = int(rng.integers(1, 5))
            cols = sorted(int(c) for c in rng.choice(n_cols, size=k_nnz, replace=False))
            col_idx_list.extend(cols)
            row_ptr.append(len(col_idx_list))
        nnz = len(col_idx_list)

        row_ptr_arr = np.array(row_ptr, dtype=np.int64)
        col_idx_arr = np.array(col_idx_list, dtype=np.int64)
        vals = rng.standard_normal((nnz, bs, bs))
        x = rng.standard_normal((n_cols, bs))

        # NumPy reference.
        y_ref = np.zeros((n_rows, bs), dtype=np.float64)
        for r in range(n_rows):
            for p_idx in range(row_ptr[r], row_ptr[r + 1]):
                y_ref[r] += vals[p_idx] @ x[col_idx_list[p_idx]]

        # 1. Pure LIR C99 execution (original un-outlined kernel).
        bsr_kernel = _make_bsr_spmv_kernel(explicit_region=False)
        y_lir = np.zeros((n_rows, bs), dtype=np.float64)
        execute_lir_c(
            bsr_kernel,
            {
                "y": y_lir,
                "row_ptr": row_ptr_arr,
                "col_idx": col_idx_arr,
                "vals": vals,
                "x": x,
                "n_rows": n_rows,
                "nnz": nnz,
                "n_cols": n_cols,
                "bs": bs,
            },
        )
        np.testing.assert_allclose(y_lir, y_ref, rtol=1e-12, atol=1e-12)

        # 2. Outline affine dense tile & specialize with Loopy (split_iname).
        outlined = outline_affine_region(bsr_kernel, 0, name="bsr_dense_tile")
        assert isinstance(outlined, OutlinedLIRProgram)
        assert verify_lir(outlined.host_kernel) == []
        assert "bsr_dense_tile" in outlined.regions
        assert "bsr_dense_tile(" in emit_c(outlined.host_kernel)
        assert "static void bsr_dense_tile(" in outlined.emit_c_combined()

        spec = specialize_region_with_loopy(
            outlined.regions["bsr_dense_tile"],
            transforms=[("split_iname", "bj", 4)],
            target="c",
        )
        assert isinstance(spec, SpecializedLoopyRegion)
        assert "bj_outer" in spec.loopy_kernel.all_inames()
        assert "bj_inner" in spec.loopy_kernel.all_inames()
        assert spec.transforms_applied == ("loopy.split_iname",)
        # Inferred parameter-index assumptions satisfy static bounds checking.
        assump_str = str(spec.loopy_kernel.assumptions)
        assert "nnz" in assump_str
        assert "n_rows" in assump_str
        assert "n_cols" in assump_str

        # 3. Execute hybrid LIR host + Loopy-specialized inner kernel natively!
        y_hybrid = np.zeros((n_rows, bs), dtype=np.float64)
        res = execute_hybrid_lir_loopy(
            outlined,
            {"bsr_dense_tile": spec},
            {
                "y": y_hybrid,
                "row_ptr": row_ptr_arr,
                "col_idx": col_idx_arr,
                "vals": vals,
                "x": x,
                "n_rows": n_rows,
                "nnz": nnz,
                "n_cols": n_cols,
                "bs": bs,
            },
        )
        assert isinstance(res, HybridExecutionResult)
        assert res.backend_kind == "hybrid-lir-c99+loopy-c"
        assert float(np.max(np.abs(y_hybrid - y_ref))) < 1e-12
        assert float(np.max(np.abs(y_hybrid - y_lir))) < 1e-12

    def test_jacobi_while_hybrid_lir_loopy_parity(self) -> None:
        """LIRWhile convergence loop + loopy-specialized stencil -> <1e-12."""
        n = 64
        tol = 1.0e-10
        max_iters = 500
        grid = np.linspace(0.0, 1.0, n, dtype=np.float64)
        rhs = (1.0 / (n - 1) ** 2) * np.sin(np.pi * grid)
        u_init = np.zeros(n, dtype=np.float64)
        u_init[0] = 0.25
        u_init[-1] = -0.5

        # NumPy reference.
        u_ref = u_init.copy()
        iters_ref = 0
        resid = 1.0e9
        while iters_ref < max_iters and resid > tol:
            u_new = u_ref.copy()
            u_new[1:-1] = 0.5 * (u_ref[:-2] + u_ref[2:] + rhs[1:-1])
            resid = float(np.max(np.abs(u_new[1:-1] - u_ref[1:-1])))
            u_ref = u_new
            iters_ref += 1

        knl = _make_jacobi_while_kernel()
        # Pure LIR C99 run.
        u_lir = u_init.copy()
        u_next_lir = u_init.copy()
        iter_lir = np.zeros(1, dtype=np.int64)
        execute_lir_c(
            knl,
            {
                "u": u_lir,
                "u_next": u_next_lir,
                "rhs": rhs,
                "iter_out": iter_lir,
                "n": n,
                "tol": tol,
                "max_iters": max_iters,
            },
        )
        assert int(iter_lir[0]) == iters_ref
        assert float(np.max(np.abs(u_lir - u_ref))) < 1e-12

        # Hybrid LIRWhile + Loopy-specialized affine stencil run.
        outlined = outline_affine_region(knl, 0, name="jacobi_stencil_step")
        spec = specialize_region_with_loopy(
            outlined.regions["jacobi_stencil_step"],
            transforms=[("split_iname", "i", 8)],
            target="c",
        )
        u_hyb = u_init.copy()
        u_next_hyb = u_init.copy()
        iter_hyb = np.zeros(1, dtype=np.int64)
        execute_hybrid_lir_loopy(
            outlined,
            {"jacobi_stencil_step": spec},
            {
                "u": u_hyb,
                "u_next": u_next_hyb,
                "rhs": rhs,
                "iter_out": iter_hyb,
                "n": n,
                "tol": tol,
                "max_iters": max_iters,
            },
        )
        assert int(iter_hyb[0]) == iters_ref
        assert float(np.max(np.abs(u_hyb - u_ref))) < 1e-12
        assert float(np.max(np.abs(u_hyb - u_lir))) < 1e-12

    def test_adaptive_stack_walk_gemm_hybrid_parity(self) -> None:
        """LIRWhile DFS stack walk + explicit LIRAffineRegion GEMM -> <1e-12."""
        rng = np.random.default_rng(7)
        # 7-node binary tree: nodes 0,1,2 internal; nodes 3,4,5,6 leaves.
        n_nodes, m = 7, 12
        left_child = np.array([1, 3, 5, -1, -1, -1, -1], dtype=np.int64)
        right_child = np.array([2, 4, 6, -1, -1, -1, -1], dtype=np.int64)
        is_leaf = np.array([0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
        a_tiles = rng.standard_normal((n_nodes, m, m))
        b_tiles = rng.standard_normal((n_nodes, m, m))

        c_ref = sum(a_tiles[idx] @ b_tiles[idx] for idx in (3, 4, 5, 6))

        knl = _make_stack_walk_tile_gemm_kernel()
        outlined = outline_affine_region(knl, "leaf_tile_gemm")
        spec = specialize_region_with_loopy(
            outlined.regions["leaf_tile_gemm"],
            transforms=[("split_iname", "k", 4)],
            target="c",
        )

        c_lir = np.zeros((m, m), dtype=np.float64)
        execute_lir_c(
            knl,
            {
                "c_accum": c_lir,
                "a_tiles": a_tiles,
                "b_tiles": b_tiles,
                "left_child": left_child,
                "right_child": right_child,
                "is_leaf": is_leaf,
                "n_nodes": n_nodes,
                "m": m,
            },
        )
        c_hyb = np.zeros((m, m), dtype=np.float64)
        execute_hybrid_lir_loopy(
            outlined,
            {"leaf_tile_gemm": spec},
            {
                "c_accum": c_hyb,
                "a_tiles": a_tiles,
                "b_tiles": b_tiles,
                "left_child": left_child,
                "right_child": right_child,
                "is_leaf": is_leaf,
                "n_nodes": n_nodes,
                "m": m,
            },
        )
        assert float(np.max(np.abs(c_lir - c_ref))) < 1e-12
        assert float(np.max(np.abs(c_hyb - c_ref))) < 1e-12
        assert float(np.max(np.abs(c_hyb - c_lir))) < 1e-12

    def test_opencl_and_cuda_loopy_specialization_with_prefetch(self) -> None:
        """Outlined affine region specializes via loopy OpenCL add_prefetch & CUDA."""
        import loopy as lp

        n_var = LIRVar("n", I64)
        m_var = LIRVar("m", I64)
        i = LIRVar("i", I64)
        j = LIRVar("j", I64)
        gemv_lir = LIRKernel(
            name="dense_gemv_region",
            params=(
                LIRParam("y", F64, shape=(m_var,)),
                LIRParam("a", F64, shape=(m_var, n_var), readonly=True),
                LIRParam("x", F64, shape=(n_var,), readonly=True),
                LIRParam("m", I64),
                LIRParam("n", I64),
            ),
            body=(
                LIRFor(
                    var="i",
                    start=0,
                    stop=m_var,
                    step=1,
                    body=(
                        LIRFor(
                            var="j",
                            start=0,
                            stop=n_var,
                            step=1,
                            body=(
                                LIRStore(
                                    "y",
                                    (i,),
                                    LIRBinary(
                                        "*",
                                        LIRLoad("a", (i, j), F64),
                                        LIRLoad("x", (j,), F64),
                                        F64,
                                    ),
                                    op="+",
                                ),
                            ),
                        ),
                    ),
                ),
            ),
        )

        # OpenCL with work-group/work-item tagging + local-memory add_prefetch!
        spec_ocl = specialize_region_with_loopy(
            gemv_lir,
            target="opencl",
            transforms=[
                ("split_iname", "i", 16, {"outer_tag": "g.0", "inner_tag": "l.0"}),
                ("split_iname", "j", 16),
                lambda k: lp.add_prefetch(k, "x", ["j_inner"], default_tag="l.auto"),
                lambda k: lp.add_inames_for_unused_hw_axes(k),
            ],
        )
        assert spec_ocl.target == "opencl"
        assert "__kernel void" in spec_ocl.code
        assert "__local double x_fetch[16]" in spec_ocl.code
        assert "barrier(CLK_LOCAL_MEM_FENCE)" in spec_ocl.code
        assert "get_group_id" in spec_ocl.code and "get_local_id" in spec_ocl.code

        # CUDA target specialization via loopy.
        spec_cuda = specialize_region_with_loopy(
            gemv_lir,
            target="cuda",
            transforms=[
                ("split_iname", "i", 32, {"outer_tag": "g.0", "inner_tag": "l.0"}),
            ],
        )
        assert spec_cuda.target == "cuda"
        assert "__global__ void" in spec_cuda.code

    def test_outline_multiple_regions_and_reject_non_affine_direct_loopy(self) -> None:
        """outline_affine_regions handles multi-region hosts; rejects LIRWhile."""
        n = LIRVar("n", I64)
        i = LIRVar("i", I64)
        knl = LIRKernel(
            name="two_stage_while",
            params=(
                LIRParam("x", F64, shape=(n,)),
                LIRParam("y", F64, shape=(n,)),
                LIRParam("n", I64),
            ),
            body=(
                LIRAlloc("step", I64, shape=(), init=LIRConst(0, I64)),
                LIRWhile(
                    cond=LIRBinary("<", LIRVar("step", I64), LIRConst(2, I64), BOOL),
                    body=(
                        LIRAffineRegion(
                            name="stage_a",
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
                                            LIRLoad("x", (i,), F64),
                                            op="+",
                                        ),
                                    ),
                                ),
                            ),
                            inputs=("x",),
                            outputs=("y",),
                            params=("n",),
                        ),
                        LIRStore(
                            "step",
                            (),
                            LIRConst(1, I64),
                            address_space=AddressSpace.PRIVATE,
                            op="+",
                        ),
                        LIRAffineRegion(
                            name="stage_b",
                            body=(
                                LIRFor(
                                    var="i",
                                    start=0,
                                    stop=n,
                                    step=1,
                                    body=(
                                        LIRStore("x", (i,), LIRConst(0.5, F64), op="*"),
                                    ),
                                ),
                            ),
                            outputs=("x",),
                            params=("n",),
                        ),
                    ),
                ),
            ),
        )
        with pytest.raises(ValueError, match="not strictly quasi-affine"):
            lir_to_loopy(knl)

        prog = outline_affine_regions(knl)
        assert list(prog.regions) == ["stage_a", "stage_b"]
        specs = {
            nm: specialize_region_with_loopy(reg, target="c")
            for nm, reg in prog.regions.items()
        }
        x = np.array([2.0, 4.0, 6.0, 8.0], dtype=np.float64)
        y = np.zeros(4, dtype=np.float64)
        execute_hybrid_lir_loopy(prog, specs, {"x": x, "y": y, "n": 4})
        # step 0: y += x0, x *= 0.5; step 1: y += 0.5*x0, x *= 0.5 -> y=1.5*x0
        np.testing.assert_allclose(y, [3.0, 6.0, 9.0, 12.0], atol=1e-14)
        np.testing.assert_allclose(x, [0.5, 1.0, 1.5, 2.0], atol=1e-14)


# ---------------------------------------------------------------------------
# 4. Peer BackendRegistry Integration & Zero-Loopy Isolation Guards
# ---------------------------------------------------------------------------


class TestPeerBackendAndZeroLoopyIsolation:
    def test_loopy_backend_peer_registration(self) -> None:
        reg = BackendRegistry(load_builtins=True, entry_point_group=None)
        backend = register_loopy_backend(reg)
        assert isinstance(backend, Backend)
        assert isinstance(backend, LoopyBackend)
        assert backend.name == "loopy"
        assert backend.caps is LOOPY_CAPS
        assert "loopy" in reg
        assert "loopy-affine" in reg
        assert reg.get("loopy") is backend
        assert reg.get("loopy-affine") is backend
        ok, reason = reg.is_available("loopy")
        assert ok is True
        assert "loopy" in reason

        # Works alongside peer LIR targets in the same registry.
        assert {"c", "cuda", "loopy", "opencl", "wasm"}.issubset(set(reg.names()))

    def test_static_ast_zero_loopy_in_lir_and_emitters(self) -> None:
        """lir package and lir_emitters package must have ZERO loopy imports."""
        lir_files = sorted((REPO_SRC / "loopty/ir/lir").rglob("*.py"))
        assert lir_files, "Expected lir package files"
        emitters_files = sorted(
            (REPO_SRC / "loopty/backends/lir_emitters").rglob("*.py")
        )
        assert emitters_files, "Expected lir_emitters package files"
        for path in (*lir_files, *emitters_files):
            rel = path.relative_to(REPO_SRC)
            tree = ast.parse(path.read_bytes())
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert not alias.name.startswith("loopy"), (
                            f"Forbidden loopy import in {rel}:{node.lineno}"
                        )
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    assert not mod.startswith("loopy"), (
                        f"Forbidden loopy import in {rel}:{node.lineno}"
                    )

    def test_subprocess_zero_loopy_isolation_on_lir_and_outlining_path(self) -> None:
        """Pure LIR, outlining, and LoopyBackend availability load ZERO loopy."""
        probe = """
import sys
sys.modules["loopy"] = None  # Hard-block any attempt to import loopy

from loopty.ir.lir import (
    BOOL, F64, I64, AddressSpace, LIRAffineRegion, LIRAlloc, LIRBinary,
    LIRConst, LIRFor, LIRKernel, LIRKernelCall, LIRLoad, LIRParam, LIRStore,
    LIRVar, LIRWhile, emit_c, is_affine_region, verify_lir,
)
from loopty.backends.loopy_outline import (
    LoopyBackend,
    execute_lir_c,
    find_affine_regions,
    outline_affine_region,
    register_loopy_backend,
)
from loopty.backends.protocol import BackendRegistry

n = LIRVar("n", I64)
i = LIRVar("i", I64)
knl = LIRKernel(
    name="pure_lir_while",
    params=(LIRParam("y", F64, shape=(n,)), LIRParam("n", I64)),
    body=(
        LIRAlloc("k", I64, shape=(), init=LIRConst(0, I64)),
        LIRWhile(
            cond=LIRBinary("<", LIRVar("k", I64), LIRConst(2, I64), BOOL),
            body=(
                LIRFor(
                    var="i", start=0, stop=n, step=1,
                    body=(LIRStore("y", (i,), LIRConst(1.5, F64), op="+"),),
                ),
                LIRStore("k", (), LIRConst(1, I64), AddressSpace.PRIVATE, op="+"),
            ),
        ),
    ),
)
assert verify_lir(knl) == []
assert not is_affine_region(knl.body, affine_vars={"n"})
cands = find_affine_regions(knl)
assert len(cands) == 1
prog = outline_affine_region(knl, cands[0], name="inner_add")
c_src = prog.emit_c_combined()
assert "static void inner_add(" in c_src
reg = BackendRegistry(load_builtins=True, entry_point_group=None)
lb = register_loopy_backend(reg)
ok, _ = lb.is_available()
assert isinstance(ok, bool)
assert sys.modules["loopy"] is None
"""
        subprocess.run([sys.executable, "-c", probe], check=True)
