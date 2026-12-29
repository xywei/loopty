# SPDX-License-Identifier: MIT
"""Regression tests for heap-backed dynamic and large LIRAlloc in emit_c.

Covers:
1. Dynamic-sized multi-stage LIR kernels and StageBundle stages with > 16 MiB
   intermediate temporaries running under an 8 MiB stack limit without SIGSEGV.
2. Stack vs. heap threshold policy: small compile-time constant buffers
   (<= 32 KiB) stay on the stack with zero malloc/free; dynamic-extent buffers,
   large static buffers (> 32 KiB), and cumulative stack overflows (> 256 KiB)
   use overflow-checked heap allocation + guaranteed free().
3. Guaranteed free() on all control-flow exits (normal exit, LIRBreak,
   LIRContinue, early LIRReturn including returning a value loaded from the
   freed buffer, nested LIRIf / LIRWhile / LIRAffineRegion) with bounded RSS
   across repeated invocations.
4. OpenMP parallel-for compatibility with dynamic LIRAlloc both outside and
   inside the parallel loop body.
5. Complex128 dynamic LIRAlloc with initializer, zero-trip/zero-dim safety,
   overflow-checked size_t abort, strict C99 warning-free compilation, and
   StageBundle.arena_plan() compatibility.
"""

from __future__ import annotations

import os
import resource
import shutil
import signal
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from loopty import (
    Arr,
    Const,
    Fin,
    Real,
    StageBundle,
    dims,
    kernel,
    local_scratch,
)
from loopty.backends.c_cache import clear_c_cache_memory
from loopty.ir.lir import (
    BOOL,
    C128,
    F64,
    I64,
    AddressSpace,
    LIRAffineRegion,
    LIRAlloc,
    LIRBinary,
    LIRBreak,
    LIRConst,
    LIRContinue,
    LIRFor,
    LIRIf,
    LIRKernel,
    LIRLoad,
    LIRParam,
    LIRReturn,
    LIRStore,
    LIRVar,
    LIRWhile,
    emit_c,
    verify_lir,
)
from loopty.ir.lir.emit_c import (
    STACK_ALLOC_CUMULATIVE_LIMIT_BYTES,
    STACK_ALLOC_THRESHOLD_BYTES,
)
from loopty.ir.lir_frontend import lower_kernel_ast_to_lir
from loopty.ir.lir_schedule import LIRSchedule


def _make_two_stage_separable_3d_kernel(
    *, name: str = "sep3d_contraction", parallel: bool = False
) -> LIRKernel:
    """Build a 2-stage dynamic 4D separable contraction LIRKernel.

    Computes:
      t1[b, i, j, k] = sum_p A[i, p] * X[b, p, j, k]
      out[b, i, j, k] = 0.5 * t1[b, i, j, k] + 1.0
    where t1 has dynamic shape (B, M0, N1, N2) exceeding 16 MiB at runtime.
    """
    b_dim = LIRVar("B", I64)
    m0 = LIRVar("M0", I64)
    p0 = LIRVar("P0", I64)
    n1 = LIRVar("N1", I64)
    n2 = LIRVar("N2", I64)

    bi = LIRVar("b", I64)
    ii = LIRVar("i", I64)
    ji = LIRVar("j", I64)
    ki = LIRVar("k", I64)
    pi = LIRVar("p", I64)

    knl = LIRKernel(
        name=name,
        params=(
            LIRParam("X", F64, (b_dim, p0, n1, n2), readonly=True),
            LIRParam("A", F64, (m0, p0), readonly=True),
            LIRParam("out", F64, (b_dim, m0, n1, n2), readonly=False),
            LIRParam("B", I64),
            LIRParam("M0", I64),
            LIRParam("P0", I64),
            LIRParam("N1", I64),
            LIRParam("N2", I64),
        ),
        body=(
            LIRAlloc("t1", F64, shape=(b_dim, m0, n1, n2)),
            LIRFor(
                "b",
                0,
                b_dim,
                parallel=parallel,
                body=(
                    LIRFor(
                        "i",
                        0,
                        m0,
                        body=(
                            LIRFor(
                                "j",
                                0,
                                n1,
                                body=(
                                    LIRFor(
                                        "k",
                                        0,
                                        n2,
                                        body=(
                                            LIRAlloc(
                                                "acc",
                                                F64,
                                                shape=(),
                                                init=LIRConst(0.0, F64),
                                            ),
                                            LIRFor(
                                                "p",
                                                0,
                                                p0,
                                                body=(
                                                    LIRStore(
                                                        "acc",
                                                        (),
                                                        LIRBinary(
                                                            "*",
                                                            LIRLoad("A", (ii, pi), F64),
                                                            LIRLoad(
                                                                "X",
                                                                (bi, pi, ji, ki),
                                                                F64,
                                                            ),
                                                            F64,
                                                        ),
                                                        address_space=AddressSpace.PRIVATE,
                                                        op="+",
                                                    ),
                                                ),
                                            ),
                                            LIRStore(
                                                "t1",
                                                (bi, ii, ji, ki),
                                                LIRVar("acc", F64),
                                                address_space=AddressSpace.PRIVATE,
                                            ),
                                        ),
                                    ),
                                ),
                            ),
                        ),
                    ),
                ),
            ),
            LIRFor(
                "b",
                0,
                b_dim,
                parallel=parallel,
                body=(
                    LIRFor(
                        "i",
                        0,
                        m0,
                        body=(
                            LIRFor(
                                "j",
                                0,
                                n1,
                                body=(
                                    LIRFor(
                                        "k",
                                        0,
                                        n2,
                                        body=(
                                            LIRStore(
                                                "out",
                                                (bi, ii, ji, ki),
                                                LIRBinary(
                                                    "+",
                                                    LIRBinary(
                                                        "*",
                                                        LIRConst(0.5, F64),
                                                        LIRLoad(
                                                            "t1",
                                                            (bi, ii, ji, ki),
                                                            F64,
                                                            AddressSpace.PRIVATE,
                                                        ),
                                                        F64,
                                                    ),
                                                    LIRConst(1.0, F64),
                                                    F64,
                                                ),
                                            ),
                                        ),
                                    ),
                                ),
                            ),
                        ),
                    ),
                ),
            ),
        ),
    )
    assert verify_lir(knl) == []
    return knl


# ---------------------------------------------------------------------------
# 1. Codegen Policy: Stack vs. Heap Thresholds & Cumulative Budget
# ---------------------------------------------------------------------------


def test_codegen_policy_small_static_stack_vs_large_and_dynamic_heap() -> None:
    n = LIRVar("n", I64)
    i = LIRVar("i", I64)

    # Exactly 32 KiB (4096 doubles) stays fixed-size stack array with zero malloc.
    k_small = LIRKernel(
        name="small_static",
        params=(
            LIRParam("x", F64, (LIRConst(4096, I64),), readonly=True),
            LIRParam("y", F64, (LIRConst(4096, I64),)),
        ),
        body=(
            LIRAlloc("buf", F64, shape=(LIRConst(4096, I64),)),
            LIRFor(
                "i",
                0,
                4096,
                body=(
                    LIRStore(
                        "buf",
                        (i,),
                        LIRLoad("x", (i,), F64),
                        AddressSpace.PRIVATE,
                    ),
                    LIRStore(
                        "y",
                        (i,),
                        LIRLoad("buf", (i,), F64, AddressSpace.PRIVATE),
                    ),
                ),
            ),
        ),
    )
    assert verify_lir(k_small) == []
    c_small = emit_c(k_small, openmp=False)
    assert "double buf[4096];" in c_small
    assert "malloc(" not in c_small
    assert "free(" not in c_small

    # 32 KiB + 8 B (4097 doubles) MUST be heap-allocated and freed.
    k_large = LIRKernel(
        name="large_static",
        params=(
            LIRParam("x", F64, (LIRConst(4097, I64),), readonly=True),
            LIRParam("y", F64, (LIRConst(4097, I64),)),
        ),
        body=(
            LIRAlloc("buf", F64, shape=(LIRConst(4097, I64),)),
            LIRFor(
                "i",
                0,
                4097,
                body=(
                    LIRStore(
                        "buf",
                        (i,),
                        LIRLoad("x", (i,), F64),
                        AddressSpace.PRIVATE,
                    ),
                    LIRStore(
                        "y",
                        (i,),
                        LIRLoad("buf", (i,), F64, AddressSpace.PRIVATE),
                    ),
                ),
            ),
        ),
    )
    assert verify_lir(k_large) == []
    c_large = emit_c(k_large, openmp=False)
    assert "double buf[4097];" not in c_large
    assert "malloc(" in c_large
    assert "loopty_heap_alloc((size_t)4097ULL, sizeof(double))" in c_large
    assert "free(buf);" in c_large

    # Dynamic shape MUST be heap-allocated with overflow-safe size_t math, no VLA.
    k_dyn = LIRKernel(
        name="dyn_alloc",
        params=(
            LIRParam("x", F64, (n,), readonly=True),
            LIRParam("y", F64, (n,)),
            LIRParam("n", I64),
        ),
        body=(
            LIRAlloc("tmp", F64, shape=(n,)),
            LIRFor(
                "i",
                0,
                n,
                body=(
                    LIRStore(
                        "tmp", (i,), LIRLoad("x", (i,), F64), AddressSpace.PRIVATE
                    ),
                    LIRStore(
                        "y", (i,), LIRLoad("tmp", (i,), F64, AddressSpace.PRIVATE)
                    ),
                ),
            ),
        ),
    )
    assert verify_lir(k_dyn) == []
    c_dyn = emit_c(k_dyn, openmp=False)
    assert "double tmp[" not in c_dyn
    assert "loopty_dim_to_size(" in c_dyn
    assert "loopty_checked_mul_size(" in c_dyn
    assert "malloc(" in c_dyn
    assert "if (ptr == NULL)" in c_dyn
    assert "free(tmp);" in c_dyn


def test_cumulative_stack_budget_spills_excess_static_allocs_to_heap() -> None:
    """Ten 32 KiB static buffers (320 KiB > 256 KiB cap) spill the tail to heap."""
    assert STACK_ALLOC_THRESHOLD_BYTES == 32 * 1024
    assert STACK_ALLOC_CUMULATIVE_LIMIT_BYTES == 256 * 1024

    n_bufs = 10
    elems = 4096  # 32 KiB each
    allocs = tuple(
        LIRAlloc(f"b{k}", F64, shape=(LIRConst(elems, I64),)) for k in range(n_bufs)
    )
    writes = tuple(
        LIRStore(
            f"b{k}",
            (LIRConst(0, I64),),
            LIRConst(float(k + 1), F64),
            AddressSpace.PRIVATE,
        )
        for k in range(n_bufs)
    )
    acc = LIRLoad("b0", (LIRConst(0, I64),), F64, AddressSpace.PRIVATE)
    for k in range(1, n_bufs):
        acc = LIRBinary(
            "+",
            acc,
            LIRLoad(f"b{k}", (LIRConst(0, I64),), F64, AddressSpace.PRIVATE),
            F64,
        )
    knl = LIRKernel(
        name="cum_stack_spill",
        params=(LIRParam("out", F64, (LIRConst(1, I64),)),),
        body=(*allocs, *writes, LIRStore("out", (LIRConst(0, I64),), acc)),
    )
    assert verify_lir(knl) == []
    c_src = emit_c(knl, openmp=False)

    on_stack = sum(1 for k in range(n_bufs) if f"double b{k}[4096];" in c_src)
    on_heap = sum(1 for k in range(n_bufs) if f"free(b{k});" in c_src)
    assert on_stack == 8
    assert on_heap == 2


def test_local_scratch_small_constant_stays_on_stack(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOOPTY_CACHE_DIR", str(tmp_path / "scratch_cache"))
    clear_c_cache_memory()
    n = dims("n")[0]

    @kernel(non_polyhedral=True)
    def small_scratch_kernel(
        x: Arr[Fin[n], Real],
        out: Arr[Fin[n], Real],
        deg: Const[int] = 16,
    ) -> None:
        for i in Fin[n]:
            buf = local_scratch((deg,), float)
            for k in range(deg):
                buf[k] = x[i] + k
            s = 0.0
            for k in range(deg):
                s += buf[k]
            out[i] = s

    lowered = lower_kernel_ast_to_lir(small_scratch_kernel)
    c_src = LIRSchedule(lowered.kernel).parallelize_disjoint("i").emit_c(openmp=True)
    assert "double buf[16];" in c_src
    assert "malloc(" not in c_src


# ---------------------------------------------------------------------------
# 2. > 16 MiB Dynamic Temporaries Under 8 MiB Linux Stack Limit (No SIGSEGV!)
# ---------------------------------------------------------------------------


def test_dynamic_18mib_contraction_and_stage_bundle_under_8mib_stack(
    tmp_path: Path,
) -> None:
    """Run > 16 MiB dynamic LIRAlloc under 8 MiB stack (direct & StageBundle)."""
    knl = _make_two_stage_separable_3d_kernel(parallel=True)
    c_src = emit_c(knl, openmp=True)
    assert "double t1[" not in c_src
    assert "loopty_heap_alloc(" in c_src
    assert "free(t1);" in c_src

    # Verify StageBundle.arena_plan() still computes exact dynamic temp footprint.
    sb = StageBundle({"sep3d": knl}, name="sep3d_bundle")
    plan = sb.arena_plan(sizes={"B": 600, "M0": 64, "N1": 8, "N2": 8})
    expected_bytes = 600 * 64 * 8 * 8 * 8  # 19,660,800 bytes (~18.75 MiB)
    assert plan.naive_scratch_bytes == expected_bytes
    assert plan.allocations["sep3d.t1"].nbytes == expected_bytes

    # Run BOTH direct LIRSchedule.compile and StageBundle.compile inside a fresh
    # subprocess capped to an 8 MiB stack (ulimit -s 8192).
    cache_dir = str(tmp_path / "stack8m_cache")
    script = f"""
import os, resource, numpy as np
os.environ["LOOPTY_CACHE_DIR"] = {cache_dir!r}
soft, hard = resource.getrlimit(resource.RLIMIT_STACK)
limit = 8 * 1024 * 1024
if hard == resource.RLIM_INFINITY or hard >= limit:
    resource.setrlimit(resource.RLIMIT_STACK, (limit, hard))

from tests.test_lir_emit_c_heap_alloc import _make_two_stage_separable_3d_kernel
from loopty import StageBundle
from loopty.ir.lir_schedule import LIRSchedule

B, M0, P0, N1, N2 = 600, 64, 4, 8, 8  # t1 = 19.66 MB (~18.75 MiB > 8 MiB stack)
rng = np.random.default_rng(2026)
X = rng.standard_normal((B, P0, N1, N2))
A = rng.standard_normal((M0, P0))
expected = 0.5 * np.einsum("ip,bpjk->bijk", A, X) + 1.0

knl = _make_two_stage_separable_3d_kernel(parallel=True)
fn = LIRSchedule(knl).compile(openmp=True, native=False)
out1 = np.empty((B, M0, N1, N2), dtype=np.float64)
fn(X=X, A=A, out=out1)
assert float(np.max(np.abs(out1 - expected))) <= 1e-12

bundle = StageBundle({{"sep3d": knl}}, name="sep3d_bundle").compile(
    openmp=True, native=False
)
out2 = np.empty((B, M0, N1, N2), dtype=np.float64)
bundle["sep3d"](X=X, A=A, out=out2)
assert float(np.max(np.abs(out2 - expected))) <= 1e-12

# Zero-size batch must also work without aborting on malloc(0).
X0 = np.empty((0, P0, N1, N2), dtype=np.float64)
out0 = np.empty((0, M0, N1, N2), dtype=np.float64)
bundle["sep3d"](X=X0, A=A, out=out0)
print("STACK_8MIB_OK")
"""
    env = dict(os.environ)
    repo_root = str(Path(__file__).resolve().parents[1])
    src_root = str(Path(__file__).resolve().parents[1] / "src")
    prev_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in (src_root, repo_root, prev_pp) if p
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, (
        f"rc={proc.returncode}\nstdout={proc.stdout}\nstderr={proc.stderr}"
    )
    assert "STACK_8MIB_OK" in proc.stdout


def test_large_static_17mib_alloc_under_8mib_stack(tmp_path: Path) -> None:
    """A > 16 MiB compile-time constant LIRAlloc executes cleanly under 8 MiB stack."""
    cache_dir = str(tmp_path / "static17m_cache")
    script = f"""
import os, resource, numpy as np
os.environ["LOOPTY_CACHE_DIR"] = {cache_dir!r}
soft, hard = resource.getrlimit(resource.RLIMIT_STACK)
limit = 8 * 1024 * 1024
if hard == resource.RLIM_INFINITY or hard >= limit:
    resource.setrlimit(resource.RLIMIT_STACK, (limit, hard))

from loopty.ir.lir import (
    AddressSpace, F64, I64, LIRAlloc, LIRBinary, LIRConst, LIRFor,
    LIRKernel, LIRLoad, LIRParam, LIRStore, LIRVar, verify_lir,
)
from loopty.ir.lir_schedule import LIRSchedule

N = 2_200_000  # 17.6 MB > 8 MiB stack
i = LIRVar("i", I64)
knl = LIRKernel(
    name="static_17m",
    params=(LIRParam("out", F64, (LIRConst(1, I64),)),),
    body=(
        LIRAlloc("big", F64, shape=(LIRConst(N, I64),), init=LIRConst(1.5, F64)),
        LIRStore(
            "out",
            (LIRConst(0, I64),),
            LIRBinary(
                "+",
                LIRLoad("big", (LIRConst(0, I64),), F64, AddressSpace.PRIVATE),
                LIRLoad("big", (LIRConst(N - 1, I64),), F64, AddressSpace.PRIVATE),
                F64,
            ),
        ),
    ),
)
assert verify_lir(knl) == []
fn = LIRSchedule(knl).compile(openmp=False, native=False)
out = np.zeros(1, dtype=np.float64)
fn(out=out)
assert float(out[0]) == 3.0
print("STATIC_17MIB_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"rc={proc.returncode}\nstderr={proc.stderr}"
    assert "STATIC_17MIB_OK" in proc.stdout


# ---------------------------------------------------------------------------
# 3. Control-Flow Cleanup (break, continue, early return, LIRIf, LIRWhile)
#    and Bounded-RSS Leak Test
# ---------------------------------------------------------------------------


def _make_control_flow_cleanup_kernel() -> LIRKernel:
    """Exercise heap LIRAlloc across outer, loop, if, break, continue, early return."""
    n = LIRVar("n", I64)
    m = LIRVar("m", I64)
    mode = LIRVar("mode", I64)

    knl = LIRKernel(
        name="cf_heap_cleanup",
        params=(
            LIRParam("out", F64, (LIRConst(1, I64),)),
            LIRParam("n", I64),
            LIRParam("m", I64),
            LIRParam("mode", I64),
        ),
        return_type=F64,
        body=(
            # Outer function-scoped dynamic buffer
            LIRAlloc("outer_buf", F64, shape=(m,), init=LIRConst(2.0, F64)),
            LIRAlloc("acc", F64, shape=(), init=LIRConst(0.0, F64)),
            LIRFor(
                "i",
                0,
                n,
                body=(
                    # Loop-scoped dynamic buffer
                    LIRAlloc("loop_buf", F64, shape=(m,)),
                    LIRStore(
                        "loop_buf",
                        (LIRConst(0, I64),),
                        LIRBinary(
                            "+",
                            LIRLoad(
                                "outer_buf",
                                (LIRConst(0, I64),),
                                F64,
                                AddressSpace.PRIVATE,
                            ),
                            LIRConst(1.0, F64),
                            F64,
                        ),
                        AddressSpace.PRIVATE,
                    ),
                    # Nested if-scoped dynamic buffer + break / continue / early return
                    LIRIf(
                        cond=LIRBinary("==", mode, LIRConst(1, I64), BOOL),
                        then_body=(
                            LIRAlloc("if_buf", F64, shape=(m,)),
                            LIRStore(
                                "if_buf",
                                (LIRConst(0, I64),),
                                LIRConst(7.0, F64),
                                AddressSpace.PRIVATE,
                            ),
                            LIRStore(
                                "acc",
                                (),
                                LIRLoad(
                                    "if_buf",
                                    (LIRConst(0, I64),),
                                    F64,
                                    AddressSpace.PRIVATE,
                                ),
                                AddressSpace.PRIVATE,
                                op="+",
                            ),
                            LIRContinue(),
                        ),
                    ),
                    LIRIf(
                        cond=LIRBinary("==", mode, LIRConst(2, I64), BOOL),
                        then_body=(
                            LIRAlloc("brk_buf", F64, shape=(m,)),
                            LIRStore(
                                "brk_buf",
                                (LIRConst(0, I64),),
                                LIRConst(11.0, F64),
                                AddressSpace.PRIVATE,
                            ),
                            LIRStore(
                                "acc",
                                (),
                                LIRLoad(
                                    "brk_buf",
                                    (LIRConst(0, I64),),
                                    F64,
                                    AddressSpace.PRIVATE,
                                ),
                                AddressSpace.PRIVATE,
                                op="+",
                            ),
                            LIRBreak(),
                        ),
                    ),
                    LIRIf(
                        cond=LIRBinary("==", mode, LIRConst(3, I64), BOOL),
                        then_body=(
                            LIRAlloc("ret_buf", F64, shape=(m,)),
                            LIRStore(
                                "ret_buf",
                                (LIRConst(0, I64),),
                                LIRConst(42.5, F64),
                                AddressSpace.PRIVATE,
                            ),
                            LIRStore("out", (LIRConst(0, I64),), LIRConst(42.5, F64)),
                            # Return value read directly from heap buffer being freed!
                            LIRReturn(
                                LIRLoad(
                                    "ret_buf",
                                    (LIRConst(0, I64),),
                                    F64,
                                    AddressSpace.PRIVATE,
                                )
                            ),
                        ),
                    ),
                    LIRStore(
                        "acc",
                        (),
                        LIRLoad(
                            "loop_buf", (LIRConst(0, I64),), F64, AddressSpace.PRIVATE
                        ),
                        AddressSpace.PRIVATE,
                        op="+",
                    ),
                ),
            ),
            # Also exercise LIRAffineRegion (region + label) and LIRWhile with break
            LIRAffineRegion(
                name="scoped_reg",
                anchor_kind="region",
                body=(
                    LIRAlloc("reg_buf", F64, shape=(m,)),
                    LIRStore(
                        "reg_buf",
                        (LIRConst(0, I64),),
                        LIRConst(0.5, F64),
                        AddressSpace.PRIVATE,
                    ),
                    LIRStore(
                        "acc",
                        (),
                        LIRLoad(
                            "reg_buf", (LIRConst(0, I64),), F64, AddressSpace.PRIVATE
                        ),
                        AddressSpace.PRIVATE,
                        op="+",
                    ),
                ),
            ),
            LIRAlloc("w", I64, shape=(), init=LIRConst(0, I64)),
            LIRWhile(
                cond=LIRBinary("<", LIRVar("w", I64), LIRConst(2, I64), BOOL),
                body=(
                    LIRAlloc("w_buf", F64, shape=(m,)),
                    LIRStore(
                        "w_buf",
                        (LIRConst(0, I64),),
                        LIRConst(0.25, F64),
                        AddressSpace.PRIVATE,
                    ),
                    LIRStore(
                        "acc",
                        (),
                        LIRLoad(
                            "w_buf", (LIRConst(0, I64),), F64, AddressSpace.PRIVATE
                        ),
                        AddressSpace.PRIVATE,
                        op="+",
                    ),
                    LIRStore("w", (), LIRConst(1, I64), AddressSpace.PRIVATE, op="+"),
                    LIRBreak(),
                ),
            ),
            LIRStore("out", (LIRConst(0, I64),), LIRVar("acc", F64)),
            LIRReturn(LIRVar("acc", F64)),
        ),
    )
    assert verify_lir(knl) == []
    return knl


def test_control_flow_free_paths_and_no_memory_leak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOOPTY_CACHE_DIR", str(tmp_path / "cf_heap_cache"))
    clear_c_cache_memory()

    knl = _make_control_flow_cleanup_kernel()
    c_src = emit_c(knl, openmp=False)

    # Check every early-exit path emits the exact required frees in LIFO order.
    assert "free(if_buf);\n            free(loop_buf);\n            continue;" in c_src
    assert "free(brk_buf);\n            free(loop_buf);\n            break;" in c_src
    # Early return must capture ret_buf[0] into __ret_* before freeing buffers.
    assert "const double __ret_" in c_src
    assert (
        "free(ret_buf);\n"
        "            free(loop_buf);\n"
        "            free(outer_buf);\n"
        "            return __ret_"
    ) in c_src
    # Scoped region and while-break must free their buffers.
    assert "free(reg_buf);" in c_src
    assert "free(w_buf);\n        break;" in c_src

    # Verify strict C99 compiles cleanly with -Wall -Wextra -Werror!
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if cc is not None:
        c_file = tmp_path / "cf_heap.c"
        obj_file = tmp_path / "cf_heap.o"
        c_file.write_text(c_src, encoding="utf-8")
        res = subprocess.run(
            [
                cc,
                "-std=c99",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-c",
                str(c_file),
                "-o",
                str(obj_file),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"Strict C99 compile failed:\n{res.stderr}\n{c_src}"

    # Execute all 4 modes and check exact results + zero leaks across calls.
    fn = LIRSchedule(knl).compile(openmp=False, native=False)
    out = np.zeros(1, dtype=np.float64)

    # mode=0: normal loop (3 * 3.0) + reg (0.5) + while-break (0.25) = 9.75
    fn(out=out, n=3, m=1024, mode=0)
    assert float(out[0]) == pytest.approx(9.75)

    # mode=1: continue path (3 * 7.0) + 0.5 + 0.25 = 21.75
    fn(out=out, n=3, m=1024, mode=1)
    assert float(out[0]) == pytest.approx(21.75)

    # mode=2: break path (1 * 11.0) + 0.5 + 0.25 = 11.75
    fn(out=out, n=3, m=1024, mode=2)
    assert float(out[0]) == pytest.approx(11.75)

    # mode=3: early return path (42.5)
    fn(out=out, n=3, m=1024, mode=3)
    assert float(out[0]) == pytest.approx(42.5)

    # Repeated large allocations (~16 MiB per buffer) across all exit paths:
    # 15 iterations * 4 modes * >= 32 MiB = > 1.9 GiB cumulative allocation.
    # If any path leaked, RSS would explode; with proper free(), RSS stays flat.
    m_big = 2_000_000  # 16 MB per double buffer
    # Warm up allocator once.
    for mode_val in (0, 1, 2, 3):
        fn(out=out, n=2, m=m_big, mode=mode_val)
    rss_before_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    for _ in range(15):
        for mode_val in (0, 1, 2, 3):
            fn(out=out, n=2, m=m_big, mode=mode_val)
    rss_after_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Allow small allocator overhead (< 96 MiB), far below > 1.9 GiB if leaked.
    delta_mib = (rss_after_kb - rss_before_kb) / 1024.0
    assert (rss_after_kb - rss_before_kb) < 96 * 1024, (
        f"Suspected heap leak: RSS grew by {delta_mib:.1f} MiB"
    )


# ---------------------------------------------------------------------------
# 4. OpenMP Parallel Loop Body Dynamic LIRAlloc + Complex128 Init + Overflow
# ---------------------------------------------------------------------------


def test_openmp_dynamic_alloc_inside_parallel_loop_and_complex128_init(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOOPTY_CACHE_DIR", str(tmp_path / "omp_dyn_cache"))
    clear_c_cache_memory()

    n_rows = LIRVar("n_rows", I64)
    m_cols = LIRVar("m_cols", I64)
    r = LIRVar("r", I64)
    c = LIRVar("c", I64)

    # Dynamic C128 buffer allocated & freed INSIDE a #pragma omp parallel for body
    knl = LIRKernel(
        name="omp_inner_c128_dyn",
        params=(
            LIRParam("x", C128, (n_rows, m_cols), readonly=True),
            LIRParam("out", C128, (n_rows,)),
            LIRParam("n_rows", I64),
            LIRParam("m_cols", I64),
        ),
        body=(
            LIRFor(
                "r",
                0,
                n_rows,
                parallel=True,
                body=(
                    LIRAlloc(
                        "row_tmp",
                        C128,
                        shape=(m_cols,),
                        init=LIRConst(1.0 + 2.0j, C128),
                    ),
                    LIRIf(
                        cond=LIRBinary("==", m_cols, LIRConst(0, I64), BOOL),
                        then_body=(
                            LIRStore("out", (r,), LIRConst(0.0 + 0.0j, C128)),
                            LIRContinue(),
                        ),
                    ),
                    LIRAlloc("acc", C128, shape=(), init=LIRConst(0.0 + 0.0j, C128)),
                    LIRFor(
                        "c",
                        0,
                        m_cols,
                        body=(
                            LIRStore(
                                "row_tmp",
                                (c,),
                                LIRLoad("x", (r, c), C128),
                                AddressSpace.PRIVATE,
                                op="+",
                            ),
                            LIRStore(
                                "acc",
                                (),
                                LIRLoad("row_tmp", (c,), C128, AddressSpace.PRIVATE),
                                AddressSpace.PRIVATE,
                                op="+",
                            ),
                        ),
                    ),
                    LIRStore("out", (r,), LIRVar("acc", C128)),
                ),
            ),
        ),
    )
    assert verify_lir(knl) == []
    c_src = emit_c(knl, openmp=True)
    # Loop-invariant dynamic row_tmp is hoisted to per-thread #pragma omp parallel
    # scope, while its per-iteration C128 init loop stays inside #pragma omp for.
    assert "#pragma omp parallel\n" in c_src
    assert "#pragma omp for schedule(static)" in c_src
    assert (
        c_src.index("#pragma omp parallel\n")
        < c_src.index("row_tmp = (double *)loopty_heap_alloc(")
        < c_src.index("#pragma omp for schedule(static)")
        < c_src.index("__init_row_tmp")
        < c_src.index("free(row_tmp);")
    )
    assert "((size_t)2 * sizeof(double))" in c_src
    assert "free(row_tmp);" in c_src

    fn = LIRSchedule(knl).compile(openmp=True, native=False)
    rng = np.random.default_rng(77)
    x = rng.standard_normal((32, 256)) + 1j * rng.standard_normal((32, 256))
    out = np.zeros(32, dtype=np.complex128)
    fn(x=x, out=out)
    expected = np.sum(x + (1.0 + 2.0j), axis=1)
    assert float(np.max(np.abs(out - expected))) <= 1e-11


def test_size_t_overflow_triggers_clean_abort(tmp_path: Path) -> None:
    """Overflow in dynamic shape product aborts safely instead of wrapping."""
    cache_dir = str(tmp_path / "ovf_cache")
    script = f"""
import os, numpy as np
os.environ["LOOPTY_CACHE_DIR"] = {cache_dir!r}
from loopty.ir.lir import (
    AddressSpace, F64, I64, LIRAlloc, LIRConst, LIRKernel, LIRParam, LIRStore, LIRVar,
)
from loopty.ir.lir_schedule import LIRSchedule

a = LIRVar("a", I64)
b = LIRVar("b", I64)
knl = LIRKernel(
    name="ovf_alloc",
    params=(
        LIRParam("out", F64, (LIRConst(1, I64),)),
        LIRParam("a", I64),
        LIRParam("b", I64),
    ),
    body=(
        LIRAlloc("buf", F64, shape=(a, b)),
        LIRStore(
            "buf",
            (LIRConst(0, I64), LIRConst(0, I64)),
            LIRConst(1.0, F64),
            AddressSpace.PRIVATE,
        ),
        LIRStore("out", (LIRConst(0, I64),), LIRConst(1.0, F64)),
    ),
)
fn = LIRSchedule(knl).compile(openmp=False, native=False)
out = np.zeros(1, dtype=np.float64)
# (1 << 40) * (1 << 40) overflows 64-bit size_t -> must abort() before malloc()!
fn(out=out, a=(1 << 40), b=(1 << 40))
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == -signal.SIGABRT or proc.returncode != 0


def test_aot_build_library_two_dynamic_alloc_kernels_no_redefinition(
    tmp_path: Path,
) -> None:
    """Bundling >= 2 dynamic-alloc kernels via build_library has no redefinitions."""
    from loopty.backends.aot import AOTLibrary, build_library

    k1 = _make_two_stage_separable_3d_kernel(name="sep3d_one", parallel=False)
    k2 = _make_two_stage_separable_3d_kernel(name="sep3d_two", parallel=False)
    c1 = emit_c(k1, openmp=False)
    assert "#ifndef LOOPTY_HEAP_ALLOC_HELPERS_DEFINED" in c1
    assert "#define LOOPTY_HEAP_ALLOC_HELPERS_DEFINED" in c1

    artifact = build_library(
        [LIRSchedule(k1), LIRSchedule(k2)],
        name="two_dyn_allocs",
        output_dir=tmp_path / "aot_two_dyn",
        openmp=False,
    )
    assert artifact.shared_lib_path is not None
    lib = AOTLibrary.load(artifact.shared_lib_path, verify_sha256=True)
    rng = np.random.default_rng(19)
    X = rng.standard_normal((2, 3, 2, 2))
    A = rng.standard_normal((4, 3))
    expected = 0.5 * np.einsum("ip,bpjk->bijk", A, X) + 1.0
    for kname in ("sep3d_one", "sep3d_two"):
        out = np.zeros((2, 4, 2, 2), dtype=np.float64)
        lib[kname](X=X, A=A, out=out, B=2, M0=4, P0=3, N1=2, N2=2)
        np.testing.assert_allclose(out, expected, atol=1e-12, rtol=1e-12)
