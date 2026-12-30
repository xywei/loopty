# SPDX-License-Identifier: MIT
"""Tests for generic zero-loopy LIR 2D register tiling, packing, and C99 emission.

Covers:
1. Generic 2D register-accumulator promotion & full-tile specialization across
   diverse kernels (dense FP64 GEMM, batched matmul, transposed GEMM, scaled
   contraction) — zero GEMM-specific templates.
2. Zero-``loopy`` ``Schedule.cache_private`` input-panel packing with exact
   bounds tightening on edge tiles and affine reader rewriting.
3. ``__restrict__`` C99 pointer emission, ``restrict=False`` toggle, and clean
   compilation under ``-std=c99 -O3 -Wall -Wextra -Werror``.
4. Negative soundness guards for ``optimize_lir`` (refusing promotion on
   self-reading reductions or non-injective target indices).
5. S2 ``strict_soundness=True`` (0 open, 0 refuted), live Lean 4 L2
   ``Schedule.certify()`` on 3-level blocked ``4x12`` GEMM, and fresh-subprocess
   zero-``loopy`` isolation.
"""

from __future__ import annotations

import ast
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, dims, kernel, reduce_sum
from loopty.backends.lir_emitters import LIRTargetAdapter
from loopty.backends.lir_lower import lower_schedule_to_lir
from loopty.ir.lir import (
    F64,
    I64,
    AddressSpace,
    LIRBinary,
    LIRConst,
    LIRFor,
    LIRKernel,
    LIRLoad,
    LIRParam,
    LIRStore,
    LIRVar,
    emit_c,
    optimize_lir,
    verify_lir,
)
from loopty.verify.decided import check_basis

REPO_SRC = Path(__file__).resolve().parents[1] / "src"


# ---------------------------------------------------------------------------
# Test Kernels (Purely Mathematical @kernel Specs)
# ---------------------------------------------------------------------------


@kernel
def _k_dense_gemm(
    a: Arr[Fin[m], Fin[k], Real],  # noqa: F821
    b: Arr[Fin[k], Fin[n], Real],  # noqa: F821
    c: Arr[Fin[m], Fin[n], Real],  # noqa: F821
):
    for i, j in c.dom:
        c[i, j] = reduce_sum(a[i, r] * b[r, j] for r in a.dom[1])


_bs, _bm, _bk, _bn = dims("bs m k n")


@kernel
def _k_batched_gemm(
    a: Arr[Fin[_bs], Fin[_bm], Fin[_bk], Real],
    b: Arr[Fin[_bs], Fin[_bk], Fin[_bn], Real],
    c: Arr[Fin[_bs], Fin[_bm], Fin[_bn], Real],
):
    for g, i, j in c.dom:
        c[g, i, j] = reduce_sum(a[g, i, r] * b[g, r, j] for r in Fin[_bk])


@kernel
def _k_gemm_nt(
    a: Arr[Fin[m], Fin[k], Real],  # noqa: F821
    bt: Arr[Fin[n], Fin[k], Real],  # noqa: F821
    c: Arr[Fin[m], Fin[n], Real],  # noqa: F821
):
    for i, j in c.dom:
        c[i, j] = reduce_sum(a[i, r] * bt[j, r] for r in a.dom[1])


@kernel
def _k_scaled_gemm(
    alpha: Real,
    a: Arr[Fin[m], Fin[k], Real],  # noqa: F821
    b: Arr[Fin[k], Fin[n], Real],  # noqa: F821
    c: Arr[Fin[m], Fin[n], Real],  # noqa: F821
):
    for i, j in c.dom:
        c[i, j] = reduce_sum(alpha * a[i, r] * b[r, j] for r in a.dom[1])


def _build_3lvl_gemm(
    *,
    pack_b: bool,
    mr: int = 4,
    nr: int = 12,
    mc_tiles: int = 8,
    nc_tiles: int = 4,
    kc: int = 64,
) -> Schedule:
    s0 = Schedule(_k_dense_gemm, strict_soundness=True).expand_reduction(
        _k_dense_gemm.c, over=(_k_dense_gemm.i, _k_dense_gemm.j)
    )
    iz, jz = s0.loops.i_zero, s0.loops.j_zero
    s = (
        s0.split(iz, mr)
        .split(jz, nr)
        .split(_k_dense_gemm.i, mr)
        .split(_k_dense_gemm.j, nr)
        .split(iz.outer, mc_tiles)
        .split(jz.outer, nc_tiles)
        .split(_k_dense_gemm.i.outer, mc_tiles)
        .split(_k_dense_gemm.j.outer, nc_tiles)
        .split(_k_dense_gemm.r, kc)
        .interchange(
            iz.outer.outer,
            _k_dense_gemm.i.outer.outer,
            jz.outer.outer,
            _k_dense_gemm.j.outer.outer,
            iz.outer.inner,
            jz.outer.inner,
            iz.inner,
            jz.inner,
            _k_dense_gemm.r.outer,
            _k_dense_gemm.j.outer.inner,
            _k_dense_gemm.i.outer.inner,
            _k_dense_gemm.r.inner,
            _k_dense_gemm.i.inner,
            _k_dense_gemm.j.inner,
        )
        .fuse(iz.outer.outer, _k_dense_gemm.i.outer.outer)
        .fuse(jz.outer.outer, _k_dense_gemm.j.outer.outer)
    )
    if pack_b:
        s = s.cache_private(
            _k_dense_gemm.b,
            at=(
                _k_dense_gemm.i.outer.outer,
                _k_dense_gemm.j.outer.outer,
                _k_dense_gemm.r.outer,
                _k_dense_gemm.j.outer.inner,
            ),
            name="b_panel",
        )
    return (
        s.unroll(_k_dense_gemm.i.inner)
        .simd(_k_dense_gemm.j.inner)
        .parallel(_k_dense_gemm.i.outer.outer)
    )


# ---------------------------------------------------------------------------
# 1. Generic Register-Accumulator Hoisting, Packing, & Numerical Parity
# ---------------------------------------------------------------------------


class TestGenericLIRRegisterTiling:
    def test_3lvl_4x12_register_tiled_gemm_hoists_accumulators_and_restrict(
        self,
    ) -> None:
        sched = _build_3lvl_gemm(pack_b=False)
        assert check_basis(sched, checked_by_calls=False).open == ()

        lir = lower_schedule_to_lir(sched)
        assert verify_lir(lir) == []
        c_src = emit_c(lir)

        # Pointer qualifiers & hoisted 4x12 scalar register accumulators.
        assert "const double *__restrict__ a" in c_src
        assert "const double *__restrict__ b" in c_src
        assert "double *__restrict__ c" in c_src
        assert "double v_reg_0_0_0 =" in c_src
        assert "double v_reg_0_3_11 =" in c_src
        assert "v_reg_0_3_11 +=" in c_src
        assert "const double v_sh_0_0_0 =" in c_src
        assert "const double v_row_0_0_3 =" in c_src
        assert "#pragma omp parallel for" in c_src

        # Restrict toggle works through both emit_c and LIRTargetAdapter.
        c_no_restrict = LIRTargetAdapter("c").compile_schedule(sched, restrict=False)
        assert "__restrict__" not in c_no_restrict

        # Numerical parity across prime, boundary, and full-tile sizes.
        fn = sched.compile_c(backend="lir")
        rng = np.random.default_rng(101)
        for m, k, n in ((1, 1, 1), (3, 5, 7), (37, 29, 43), (65, 71, 53), (96, 80, 96)):
            a = rng.standard_normal((m, k))
            b = rng.standard_normal((k, n))
            c = np.full((m, n), np.nan)
            fn(a=a, b=b, c=c)
            assert float(np.max(np.abs(c - a @ b))) < 1e-12

    def test_3lvl_4x12_cache_private_b_panel_packing_and_edge_safety(self) -> None:
        sched = _build_3lvl_gemm(pack_b=True)
        assert check_basis(sched, checked_by_calls=False).open == ()

        lir = lower_schedule_to_lir(sched)
        assert verify_lir(lir) == []
        c_src = emit_c(lir)

        # Private B-panel allocated (64 * 12 = 768) and read inside micro-kernel.
        assert "double b_panel[768];" in c_src
        assert "const double v_sh_0_0_0 = b_panel[" in c_src
        assert "double v_reg_0_3_11 =" in c_src
        assert "double *__restrict__ c" in c_src

        fn = sched.compile_c(backend="lir")
        rng = np.random.default_rng(202)
        for m, k, n in (
            (1, 1, 1),
            (3, 5, 7),
            (37, 29, 43),
            (65, 71, 53),
            (128, 128, 128),
        ):
            a = rng.standard_normal((m, k))
            b = rng.standard_normal((k, n))
            c = np.full((m, n), np.nan)
            fn(a=a, b=b, c=c)
            assert float(np.max(np.abs(c - a @ b))) < 1e-12

    def test_generic_register_hoisting_works_on_batched_gemm(self) -> None:
        """Proves zero GEMM-specific templates: 3D batched matmul uses the same pass."""
        s0 = Schedule(_k_batched_gemm, strict_soundness=True).expand_reduction(
            _k_batched_gemm.c, over=(_k_batched_gemm.i, _k_batched_gemm.j)
        )
        iz, jz = s0.loops.i_zero, s0.loops.j_zero
        sched = (
            s0.split(iz, 4)
            .split(jz, 8)
            .split(_k_batched_gemm.i, 4)
            .split(_k_batched_gemm.j, 8)
            .interchange(
                _k_batched_gemm.g,
                iz.outer,
                _k_batched_gemm.i.outer,
                jz.outer,
                _k_batched_gemm.j.outer,
                iz.inner,
                jz.inner,
                _k_batched_gemm.r,
                _k_batched_gemm.i.inner,
                _k_batched_gemm.j.inner,
            )
            .fuse(iz.outer, _k_batched_gemm.i.outer)
            .fuse(jz.outer, _k_batched_gemm.j.outer)
            .unroll(_k_batched_gemm.i.inner)
            .simd(_k_batched_gemm.j.inner)
            .parallel(_k_batched_gemm.g)
        )
        lir = lower_schedule_to_lir(sched)
        assert verify_lir(lir) == []
        c_src = emit_c(lir)
        assert "double v_reg_0_0_0 =" in c_src
        assert "double v_reg_0_3_7 =" in c_src

        fn = sched.compile_c(backend="lir")
        rng = np.random.default_rng(303)
        a = rng.standard_normal((3, 19, 17))
        b = rng.standard_normal((3, 17, 25))
        c = np.full((3, 19, 25), np.nan)
        fn(a=a, b=b, c=c)
        assert float(np.max(np.abs(c - np.matmul(a, b)))) < 1e-12

    def test_generic_register_hoisting_works_on_transposed_and_scaled_gemm(
        self,
    ) -> None:
        """Proves generality on A @ B^T and alpha * A @ B contractions."""
        # 1) A @ B^T
        s0 = Schedule(_k_gemm_nt, strict_soundness=True).expand_reduction(
            _k_gemm_nt.c, over=(_k_gemm_nt.i, _k_gemm_nt.j)
        )
        iz, jz = s0.loops.i_zero, s0.loops.j_zero
        s_nt = (
            s0.split(iz, 4)
            .split(jz, 8)
            .split(_k_gemm_nt.i, 4)
            .split(_k_gemm_nt.j, 8)
            .interchange(
                iz.outer,
                _k_gemm_nt.i.outer,
                jz.outer,
                _k_gemm_nt.j.outer,
                iz.inner,
                jz.inner,
                _k_gemm_nt.r,
                _k_gemm_nt.i.inner,
                _k_gemm_nt.j.inner,
            )
            .fuse(iz.outer, _k_gemm_nt.i.outer)
            .fuse(jz.outer, _k_gemm_nt.j.outer)
            .unroll(_k_gemm_nt.i.inner)
            .simd(_k_gemm_nt.j.inner)
        )
        c_nt = emit_c(lower_schedule_to_lir(s_nt))
        assert "double v_reg_0_3_7 =" in c_nt
        fn_nt = s_nt.compile_c(backend="lir")
        rng = np.random.default_rng(404)
        a = rng.standard_normal((21, 19))
        bt = rng.standard_normal((29, 19))
        c = np.full((21, 29), np.nan)
        fn_nt(a=a, bt=bt, c=c)
        assert float(np.max(np.abs(c - a @ bt.T))) < 1e-12

        # 2) alpha * A @ B
        s1 = Schedule(_k_scaled_gemm, strict_soundness=True).expand_reduction(
            _k_scaled_gemm.c, over=(_k_scaled_gemm.i, _k_scaled_gemm.j)
        )
        iz1, jz1 = s1.loops.i_zero, s1.loops.j_zero
        s_sc = (
            s1.split(iz1, 4)
            .split(jz1, 8)
            .split(_k_scaled_gemm.i, 4)
            .split(_k_scaled_gemm.j, 8)
            .interchange(
                iz1.outer,
                _k_scaled_gemm.i.outer,
                jz1.outer,
                _k_scaled_gemm.j.outer,
                iz1.inner,
                jz1.inner,
                _k_scaled_gemm.r,
                _k_scaled_gemm.i.inner,
                _k_scaled_gemm.j.inner,
            )
            .fuse(iz1.outer, _k_scaled_gemm.i.outer)
            .fuse(jz1.outer, _k_scaled_gemm.j.outer)
            .unroll(_k_scaled_gemm.i.inner)
            .simd(_k_scaled_gemm.j.inner)
        )
        c_sc = emit_c(lower_schedule_to_lir(s_sc))
        assert "double v_reg_0_3_7 =" in c_sc
        fn_sc = s_sc.compile_c(backend="lir")
        b = rng.standard_normal((19, 29))
        c2 = np.full((21, 29), np.nan)
        fn_sc(alpha=2.25, a=a, b=b, c=c2)
        assert float(np.max(np.abs(c2 - 2.25 * (a @ b)))) < 1e-12


# ---------------------------------------------------------------------------
# 2. Negative Soundness Checks for optimize_lir
# ---------------------------------------------------------------------------


class TestOptimizeLIRSoundnessGuards:
    def test_refuses_promotion_when_target_buffer_read_elsewhere_in_rhs(self) -> None:
        # c[i, j] += c[i, 0] * a[i, r] has a cross-cell read of c inside contrib.
        c_read = LIRLoad(
            "c", (LIRVar("i", I64), LIRConst(0, I64)), F64, AddressSpace.GLOBAL
        )
        a_read = LIRLoad(
            "a", (LIRVar("i", I64), LIRVar("r", I64)), F64, AddressSpace.GLOBAL
        )
        k = LIRKernel(
            name="self_read_guard",
            params=(
                LIRParam("a", F64, (LIRConst(4, I64), LIRVar("K", I64)), readonly=True),
                LIRParam("c", F64, (LIRConst(4, I64), LIRConst(4, I64))),
                LIRParam("K", I64),
            ),
            body=(
                LIRFor(
                    "r",
                    0,
                    LIRVar("K", I64),
                    body=(
                        LIRFor(
                            "i",
                            0,
                            4,
                            unroll=4,
                            body=(
                                LIRFor(
                                    "j",
                                    0,
                                    4,
                                    vector_lanes=4,
                                    body=(
                                        LIRStore(
                                            "c",
                                            (LIRVar("i", I64), LIRVar("j", I64)),
                                            LIRBinary("*", c_read, a_read, F64),
                                            AddressSpace.GLOBAL,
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
        assert verify_lir(k) == []
        opt = optimize_lir(k)
        assert verify_lir(opt) == []
        c_opt = emit_c(opt)
        assert "__reg_" not in c_opt and "v_reg_" not in c_opt

    def test_refuses_promotion_on_non_injective_target_indices(self) -> None:
        # c[0, j] ignores i -> colliding writes across i must NOT be promoted.
        k = LIRKernel(
            name="non_injective_guard",
            params=(
                LIRParam("a", F64, (LIRConst(4, I64), LIRVar("K", I64)), readonly=True),
                LIRParam("c", F64, (LIRConst(4, I64), LIRConst(4, I64))),
                LIRParam("K", I64),
            ),
            body=(
                LIRFor(
                    "r",
                    0,
                    LIRVar("K", I64),
                    body=(
                        LIRFor(
                            "i",
                            0,
                            4,
                            unroll=4,
                            body=(
                                LIRFor(
                                    "j",
                                    0,
                                    4,
                                    vector_lanes=4,
                                    body=(
                                        LIRStore(
                                            "c",
                                            (LIRConst(0, I64), LIRVar("j", I64)),
                                            LIRLoad(
                                                "a",
                                                (LIRVar("i", I64), LIRVar("r", I64)),
                                                F64,
                                                AddressSpace.GLOBAL,
                                            ),
                                            AddressSpace.GLOBAL,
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
        assert verify_lir(k) == []
        opt = optimize_lir(k)
        assert verify_lir(opt) == []
        c_opt = emit_c(opt)
        assert "__reg_" not in c_opt and "v_reg_" not in c_opt


# ---------------------------------------------------------------------------
# 3. Live Lean 4 L2 Certification + Strict Zero-loopy Isolation
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def _require_lean() -> None:
    if shutil.which("lean") and not os.environ.get("LANKY_LEAN_DISABLE"):
        return
    if os.environ.get("LANKY_LEAN_TEST_REQUIRED"):
        pytest.fail("LANKY_LEAN_TEST_REQUIRED is set, but Lean is unavailable")
    pytest.skip("Lean unavailable or disabled (LANKY_LEAN_DISABLE)")


@pytest.mark.lean
@pytest.mark.usefixtures("_require_lean")
def test_3lvl_4x12_gemm_live_lean_l2_certified_and_lir_compiled() -> None:
    sched = _build_3lvl_gemm(pack_b=False)
    assert check_basis(sched, checked_by_calls=False).open == ()
    lir = lower_schedule_to_lir(sched, certify=True)
    assert verify_lir(lir) == []
    c_src = emit_c(lir)
    assert "double v_reg_0_3_11 =" in c_src

    fn = sched.compile_c(backend="lir")
    rng = np.random.default_rng(505)
    a = rng.standard_normal((29, 31))
    b = rng.standard_normal((31, 37))
    c = np.full((29, 37), np.nan)
    fn(a=a, b=b, c=c)
    assert float(np.max(np.abs(c - a @ b))) < 1e-12


def test_zero_loopy_ast_and_subprocess_register_tiled_gemm(tmp_path: Path) -> None:
    lir_files = sorted((REPO_SRC / "loopty/ir/lir").rglob("*.py"))
    assert lir_files, "Expected lir package files"
    emitters_files = sorted(
        (REPO_SRC / "loopty/backends/lir_emitters").rglob("*.py")
    )
    assert emitters_files, "Expected lir_emitters package files"
    for path in (
        *lir_files,
        REPO_SRC / "loopty/backends/lir_lower.py",
        *emitters_files,
    ):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        roots: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                roots.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                roots.add(node.module.split(".")[0])
        rel = path.relative_to(REPO_SRC)
        assert "loopy" not in roots, f"Unexpected loopy import in {rel}"

    cc = shutil.which("gcc") or shutil.which("clang") or shutil.which("cc")
    if cc is None:
        pytest.skip("No C compiler available")

    env = dict(os.environ)
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{REPO_SRC}{os.pathsep}{existing_pp}" if existing_pp else str(REPO_SRC)
    )
    script = f"""
import ctypes, subprocess, sys
from pathlib import Path
import numpy as np
from loopty.ir.lir import (
    F64, I64, AddressSpace, LIRBinary, LIRConst, LIRFor, LIRKernel,
    LIRLoad, LIRParam, LIRStore, LIRVar, emit_c, optimize_lir, verify_lir,
)

# Direct zero-loopy LIR 4x12 tiled GEMM kernel (with dynamic min tile bounds)
m_var, n_var, k_var = LIRVar("m", I64), LIRVar("n", I64), LIRVar("k", I64)
io, jo, r, ii, ji = (LIRVar(x, I64) for x in ("io", "jo", "r", "ii", "ji"))
i_idx = LIRBinary("+", LIRBinary("*", LIRConst(4, I64), io, I64), ii, I64)
j_idx = LIRBinary("+", LIRBinary("*", LIRConst(12, I64), jo, I64), ji, I64)
i_rem = LIRBinary("-", m_var, LIRBinary("*", LIRConst(4, I64), io, I64), I64)
j_rem = LIRBinary("-", n_var, LIRBinary("*", LIRConst(12, I64), jo, I64), I64)

io_hi = LIRBinary(
    "//", LIRBinary("+", m_var, LIRConst(3, I64), I64), LIRConst(4, I64), I64
)
jo_hi = LIRBinary(
    "//", LIRBinary("+", n_var, LIRConst(11, I64), I64), LIRConst(12, I64), I64
)
ii_hi = LIRBinary("min", LIRConst(4, I64), i_rem, I64)
ji_hi = LIRBinary("min", LIRConst(12, I64), j_rem, I64)
c_ld = LIRLoad("c", (i_idx, j_idx), F64, AddressSpace.GLOBAL)
a_ld = LIRLoad("a", (i_idx, r), F64, AddressSpace.GLOBAL)
b_ld = LIRLoad("b", (r, j_idx), F64, AddressSpace.GLOBAL)
upd = LIRStore(
    "c",
    (i_idx, j_idx),
    LIRBinary("+", c_ld, LIRBinary("*", a_ld, b_ld, F64), F64),
    AddressSpace.GLOBAL,
)

kern = LIRKernel(
    name="zero_loopy_reg_gemm",
    params=(
        LIRParam("a", F64, (m_var, k_var), readonly=True),
        LIRParam("b", F64, (k_var, n_var), readonly=True),
        LIRParam("c", F64, (m_var, n_var)),
        LIRParam("m", I64),
        LIRParam("n", I64),
        LIRParam("k", I64),
    ),
    body=(
        LIRFor(
            "io", 0, io_hi, parallel=True,
            body=(
                LIRFor(
                    "jo", 0, jo_hi,
                    body=(
                        LIRFor(
                            "r", 0, k_var,
                            body=(
                                LIRFor(
                                    "ii", 0, ii_hi, unroll=4,
                                    body=(
                                        LIRFor(
                                            "ji", 0, ji_hi, vector_lanes=12,
                                            body=(upd,),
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

opt = optimize_lir(kern)
assert verify_lir(opt) == []
c_src = emit_c(opt)
assert "*__restrict__ c" in c_src
assert "double v_reg_0_3_11 =" in c_src
assert "loopy" not in sys.modules

src_path = Path({str(tmp_path)!r}) / "zero_loopy_reg_gemm.c"
so_path = Path({str(tmp_path)!r}) / "zero_loopy_reg_gemm.so"
src_path.write_text(c_src, encoding="utf-8")
subprocess.run(
    [{cc!r}, "-std=c99", "-O3", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
     str(src_path), "-o", str(so_path), "-lm"],
    check=True,
)
lib = ctypes.CDLL(str(so_path))
fn = lib.zero_loopy_reg_gemm
fn.argtypes = [
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
]
rng = np.random.default_rng(77)
a = rng.standard_normal((23, 19))
b = rng.standard_normal((19, 31))
c = np.zeros((23, 31), dtype=np.float64)
fn(
    a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    b.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    23, 31, 19,
)
assert float(np.max(np.abs(c - a @ b))) < 1e-12
assert "loopy" not in sys.modules
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
