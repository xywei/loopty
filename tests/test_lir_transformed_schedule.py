# SPDX-License-Identifier: MIT
"""Tests for soundness-gated zero-loopy ``Schedule -> LIR -> C99`` lowering.

Covers:
1. Real transformed ``Schedule`` lowering through ``lower_schedule_to_lir`` and
   ``Schedule.compile_c(backend="lir")`` for ``split``, ``tile``, ``interchange``,
   ``reorder``, ``unroll``, ``vectorize``/``simd``, ``parallel`` (OpenMP),
   ``skew``, ``expand_reduction``, ``tile_sums`` (contracted private windows),
   and split unexpanded reductions.
2. Exact soundness-gate parity with the ``loopy`` path: illegal transforms
   (``IllegalCast``), S2 ``strict_soundness`` / ``UndecidedBuild`` / ``waive``,
   and ``proof_gate`` refusals.
3. Live L2 ``Schedule.certify()`` (Lean 4 ``omega``) on the flagship transformed
   3D stencil and GEMM schedules when ``lean`` is available, plus fp64 numerical
   parity ``< 1e-12`` against NumPy.
4. Static AST and fresh-subprocess zero-``loopy`` import guards.
"""

from __future__ import annotations

import ast
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from lanky.prelude import Int, Real

from loopty import Arr, Fin, Schedule, kernel, reduce_sum
from loopty.backends.lir_emitters import LIRTargetAdapter
from loopty.backends.lir_lower import lower_schedule_to_lir
from loopty.ir.lir import emit_c, verify_lir
from loopty.schedule import IllegalCast
from loopty.verify.decided import UndecidedBuild, check_basis, strict, waive

REPO_SRC = Path(__file__).resolve().parents[1] / "src"


# ---------------------------------------------------------------------------
# Test Kernels (Purely Mathematical @kernel Specs)
# ---------------------------------------------------------------------------


@kernel
def _k_scale(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):  # noqa: F821
    for i in y.dom:
        y[i] = 2.5 * x[i] + 1.0


@kernel
def _k_stencil_3d_7pt(
    u: Arr[Fin[nz + 2], Fin[ny + 2], Fin[nx + 2], Real],  # noqa: F821
    out: Arr[Fin[nz], Fin[ny], Fin[nx], Real],  # noqa: F821
):
    for z, y, x in out.dom:
        out[z, y, x] = 0.5 * u[z + 1, y + 1, x + 1] + 0.08333333333333333 * (
            u[z, y + 1, x + 1]
            + u[z + 2, y + 1, x + 1]
            + u[z + 1, y, x + 1]
            + u[z + 1, y + 2, x + 1]
            + u[z + 1, y + 1, x]
            + u[z + 1, y + 1, x + 2]
        )


@kernel
def _k_gemm(
    a: Arr[Fin[m], Fin[k], Real],  # noqa: F821
    b: Arr[Fin[k], Fin[n], Real],  # noqa: F821
    c: Arr[Fin[m], Fin[n], Real],  # noqa: F821
):
    for i, j in c.dom:
        c[i, j] = reduce_sum(a[i, r] * b[r, j] for r in a.dom[1])


@kernel
def _k_wavefront(a: Arr[Fin[m], Fin[n], Real]):  # noqa: F821
    for i, j in a.dom:
        if i > 0 and j > 0:
            a[i, j] = 0.5 * (a[i - 1, j] + a[i, j - 1])


@kernel
def _k_recurrence_1d(x: Arr[Fin[n], Real]):  # noqa: F821
    for i in x.dom:
        if i > 0:
            x[i] = x[i] + 0.5 * x[i - 1]


@kernel(non_polyhedral=True)
def _k_gather_undecided(
    idx: Arr[Fin[n], Int],  # noqa: F821
    x: Arr[Fin[m], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    for i in y.dom:
        y[i] = x[idx[i]]


GATHER_READ_FACT = "in-bounds:_k_gather_undecided:S0:read:x[idx[i]]"


# ---------------------------------------------------------------------------
# 1. Transformed Schedule -> LIR -> C99 Codegen & Numerical Parity
# ---------------------------------------------------------------------------


class TestTransformedScheduleLIR:
    def test_split_unroll_simd_parallel_1d(self) -> None:
        sched = (
            Schedule(_k_scale, strict_soundness=True)
            .split(_k_scale.i, 8)
            .simd(_k_scale.i.inner)
            .parallel(_k_scale.i.outer)
        )
        lir = lower_schedule_to_lir(sched)
        assert verify_lir(lir) == []
        c_src = emit_c(lir)
        assert "i_outer" in c_src
        assert "i_inner" in c_src
        assert "#pragma omp parallel for" in c_src
        assert "#pragma omp simd" in c_src
        assert "#pragma GCC ivdep" in c_src

        fn = sched.compile_c(backend="lir")
        rng = np.random.default_rng(11)
        x = rng.standard_normal(53)  # non-multiple of 8
        y = np.empty_like(x)
        fn(x=x, y=y)
        np.testing.assert_allclose(y, 2.5 * x + 1.0, rtol=1e-13, atol=1e-13)

    def test_vectorize_and_unroll_factor_c99_pragmas(self) -> None:
        sched_vec = Schedule(_k_scale, strict_soundness=True).vectorize(_k_scale.i, 4)
        c_vec = LIRTargetAdapter("c").compile_schedule(sched_vec)
        assert "i_outer" in c_vec and "i_inner" in c_vec
        assert "#pragma omp simd" in c_vec

        sched_unr = Schedule(_k_scale, strict_soundness=True).unroll(_k_scale.i, 4)
        c_unr = LIRTargetAdapter("c").compile_schedule(sched_unr)
        assert "i_outer" in c_unr and "i_inner" in c_unr
        assert "#pragma GCC unroll 4" in c_unr

        rng = np.random.default_rng(13)
        x = rng.standard_normal(31)
        for sched in (sched_vec, sched_unr):
            fn = sched.compile_c(backend="lir")
            y = np.empty_like(x)
            fn(x=x, y=y)
            np.testing.assert_allclose(y, 2.5 * x + 1.0, rtol=1e-13, atol=1e-13)

    def test_3d_stencil_tile_interchange_unroll_simd_parallel(self) -> None:
        sched = (
            Schedule(_k_stencil_3d_7pt, strict_soundness=True)
            .tile(_k_stencil_3d_7pt.z, _k_stencil_3d_7pt.y, 4, 8)
            .interchange(
                _k_stencil_3d_7pt.z.outer,
                _k_stencil_3d_7pt.y.outer,
                _k_stencil_3d_7pt.y.inner,
                _k_stencil_3d_7pt.z.inner,
                _k_stencil_3d_7pt.x,
            )
            .unroll(_k_stencil_3d_7pt.z.inner)
            .simd(_k_stencil_3d_7pt.x)
            .parallel(_k_stencil_3d_7pt.z.outer)
        )
        c_src = LIRTargetAdapter("c").compile_schedule(sched)
        # Verify loop order in emitted C matches transformed schedule.
        pos_zo = c_src.index("for (int64_t z_outer")
        pos_yo = c_src.index("for (int64_t y_outer")
        pos_yi = c_src.index("for (int64_t y_inner")
        pos_zi = c_src.index("for (int64_t z_inner")
        pos_x = c_src.index("for (int64_t x")
        assert pos_zo < pos_yo < pos_yi < pos_zi < pos_x
        assert "#pragma omp parallel for" in c_src
        assert "#pragma GCC unroll 4" in c_src
        assert "#pragma omp simd" in c_src

        fn = sched.compile_c(backend="lir")
        rng = np.random.default_rng(17)
        u = rng.standard_normal((19, 27, 35))
        out = np.empty((17, 25, 33))
        fn(u=u, out=out)
        ref = 0.5 * u[1:-1, 1:-1, 1:-1] + 0.08333333333333333 * (
            u[:-2, 1:-1, 1:-1]
            + u[2:, 1:-1, 1:-1]
            + u[1:-1, :-2, 1:-1]
            + u[1:-1, 2:, 1:-1]
            + u[1:-1, 1:-1, :-2]
            + u[1:-1, 1:-1, 2:]
        )
        assert float(np.max(np.abs(out - ref))) < 1e-13

    def test_gemm_expand_reduction_tiled_fused_simd_parallel(self) -> None:
        s0 = Schedule(_k_gemm, strict_soundness=True).expand_reduction(
            _k_gemm.c, over=_k_gemm.j
        )
        jz = s0.loops.j_zero
        sched = (
            s0.split(_k_gemm.i, 16)
            .split(jz, 16)
            .split(_k_gemm.j, 16)
            .interchange(
                _k_gemm.i.outer,
                jz.outer,
                _k_gemm.j.outer,
                _k_gemm.i.inner,
                _k_gemm.r,
                jz.inner,
                _k_gemm.j.inner,
            )
            .fuse(jz.outer, _k_gemm.j.outer)
            .simd(_k_gemm.j.inner)
            .parallel(_k_gemm.i.outer)
        )
        c_src = LIRTargetAdapter("c").compile_schedule(sched)
        assert "#pragma omp parallel for" in c_src
        assert "#pragma omp simd" in c_src
        assert "i_outer" in c_src and "j_inner" in c_src

        fn = sched.compile_c(backend="lir")
        rng = np.random.default_rng(19)
        a = rng.standard_normal((37, 29))
        b = rng.standard_normal((29, 43))
        c = np.empty((37, 43))
        fn(a=a, b=b, c=c)
        assert float(np.max(np.abs(c - a @ b))) < 1e-12

    def test_gemm_tile_sums_contracted_private_window(self) -> None:
        sched = (
            Schedule(_k_gemm, strict_soundness=True)
            .tile_sums(_k_gemm.j, 8)
            .parallel(_k_gemm.i)
        )
        c_src = LIRTargetAdapter("c").compile_schedule(sched)
        # Contracted private window c_sum[8] is allocated inside the parallel loop
        # with modulo simplified away to direct lane indexing.
        assert "double c_sum[8];" in c_src
        assert "loopty_mod_i64" not in c_src
        assert "#pragma omp parallel for" in c_src
        assert "#pragma omp simd" in c_src

        fn = sched.compile_c(backend="lir")
        rng = np.random.default_rng(23)
        a = rng.standard_normal((33, 27))
        b = rng.standard_normal((27, 45))
        c = np.empty((33, 45))
        fn(a=a, b=b, c=c)
        assert float(np.max(np.abs(c - a @ b))) < 1e-12

    def test_split_unexpanded_reduction_and_unroll(self) -> None:
        sched = (
            Schedule(_k_gemm, strict_soundness=True)
            .split(_k_gemm.r, 4)
            .unroll(_k_gemm.r.inner)
            .parallel(_k_gemm.i)
        )
        c_src = LIRTargetAdapter("c").compile_schedule(sched)
        assert "r_outer" in c_src and "r_inner" in c_src
        assert "#pragma GCC unroll 4" in c_src

        fn = sched.compile_c(backend="lir")
        rng = np.random.default_rng(29)
        a = rng.standard_normal((19, 23))
        b = rng.standard_normal((23, 17))
        c = np.empty((19, 17))
        fn(a=a, b=b, c=c)
        assert float(np.max(np.abs(c - a @ b))) < 1e-12

    def test_skew_wavefront_schedule_lir_parity(self) -> None:
        sched = (
            Schedule(_k_wavefront, strict_soundness=True)
            .skew(_k_wavefront.j, by=_k_wavefront.i, factor=1)
            .interchange(_k_wavefront.j, _k_wavefront.i)
        )
        c_src = LIRTargetAdapter("c").compile_schedule(sched)
        assert c_src.index("for (int64_t j") < c_src.index("for (int64_t i")

        fn = sched.compile_c(backend="lir")
        rng = np.random.default_rng(31)
        a0 = rng.standard_normal((15, 19))
        a_lir = a0.copy()
        a_ref = a0.copy()
        fn(a=a_lir)
        for i in range(1, a_ref.shape[0]):
            for j in range(1, a_ref.shape[1]):
                a_ref[i, j] = 0.5 * (a_ref[i - 1, j] + a_ref[i, j - 1])
        assert float(np.max(np.abs(a_lir - a_ref))) < 1e-14

    def test_multitarget_adapter_accepts_transformed_schedule(self) -> None:
        sched = (
            Schedule(_k_scale, strict_soundness=True)
            .split(_k_scale.i, 16)
            .parallel(_k_scale.i.outer)
        )
        ocl_src = LIRTargetAdapter("opencl").compile_schedule(sched)
        cuda_src = LIRTargetAdapter("cuda").compile_schedule(sched)
        assert "__kernel void _k_scale(" in ocl_src
        assert "get_global_id(0)" in ocl_src
        assert '__global__ void _k_scale(' in cuda_src
        assert "blockIdx.x" in cuda_src

    def test_compile_c_rejects_invalid_backend_and_strided_lir(self) -> None:
        sched = Schedule(_k_scale, strict_soundness=True)
        with pytest.raises(ValueError, match="expected 'loopy' or 'lir'"):
            sched.compile_c(backend="unknown")
        with pytest.raises(NotImplementedError, match="strided"):
            sched.compile_c(backend="lir", strided=True)


# ---------------------------------------------------------------------------
# 2. Exact Soundness Gate Parity (Refusals Identical to loopy Path)
# ---------------------------------------------------------------------------


class TestLIRSoundnessGateParity:
    def test_illegal_interchange_and_parallel_refused(self) -> None:
        # Loop-carried dependence in 1D recurrence refuses parallelization.
        with pytest.raises(IllegalCast):
            Schedule(_k_recurrence_1d).parallel(_k_recurrence_1d.i)

        # Illegal wavefront parallelization on unskewed outer loop is refused.
        with pytest.raises(IllegalCast):
            Schedule(_k_wavefront).parallel(_k_wavefront.i)

    def test_strict_soundness_undecided_refused_and_waive_honored(self) -> None:
        sched_unwaived = Schedule(_k_gather_undecided, strict_soundness=True)

        # Identical UndecidedBuild refusal on lower_schedule_to_lir,
        # LIRTargetAdapter, and Schedule.compile_c(backend="lir").
        with pytest.raises(UndecidedBuild, match=re.escape(GATHER_READ_FACT)):
            lower_schedule_to_lir(sched_unwaived)
        with pytest.raises(UndecidedBuild, match=re.escape(GATHER_READ_FACT)):
            LIRTargetAdapter("c").compile_schedule(sched_unwaived)
        with pytest.raises(UndecidedBuild, match=re.escape(GATHER_READ_FACT)):
            sched_unwaived.compile_c(backend="lir")

        # Ambient strict() also refuses an ordinary schedule without waiver.
        with strict(), pytest.raises(UndecidedBuild, match=re.escape(GATHER_READ_FACT)):
            Schedule(_k_gather_undecided).compile_c(backend="lir")

        # Schedule.waive(...) allows the exact same LIR path to build and run.
        sched_waived = sched_unwaived.waive(
            GATHER_READ_FACT, reason="caller bounds idx < m"
        ).split(_k_gather_undecided.i, 4)
        fn = sched_waived.compile_c(backend="lir")
        idx = np.array([2, 0, 3, 1, 2], dtype=np.int64)
        x = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64)
        y = np.empty(5, dtype=np.float64)
        fn(idx=idx, x=x, y=y)
        np.testing.assert_allclose(y, x[idx], rtol=1e-15, atol=1e-15)

        # Context-manager waive(...) also works with lower_schedule_to_lir.
        with strict(), waive(GATHER_READ_FACT, reason="ambient waiver"):
            lir = lower_schedule_to_lir(Schedule(_k_gather_undecided))
            assert verify_lir(lir) == []

    def test_proof_gate_refuses_refuted_schedule_on_lir_path(self) -> None:
        # Ordering j_zero outside i_inner while i_inner encloses both S0_zero and S0
        # yields a refuted buildable fact caught by proof_gate identically to loopy.
        sched_bad = (
            Schedule(_k_gemm, strict_soundness=True)
            .expand_reduction(_k_gemm.c, over=_k_gemm.j)
            .tile(_k_gemm.i, _k_gemm.j, 16, 16)
            .reorder(
                _k_gemm.i.outer,
                _k_gemm.j.outer,
                _k_gemm.r,
                _k_gemm.i.inner,
                _k_gemm.j.inner,
            )
        )
        with pytest.raises(ValueError, match="proof_gate refused"):
            lower_schedule_to_lir(sched_bad)
        with pytest.raises(ValueError, match="proof_gate refused"):
            sched_bad.compile_c(backend="lir")


# ---------------------------------------------------------------------------
# 3. Live L2 Schedule.certify() (Lean 4 omega) + Numerical Parity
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
class TestLiveL2LeanCertificationWithLIR:
    def test_flagship_stencil_and_gemm_lean_certified_and_lir_compiled(self) -> None:
        # 1) 3D 7-point stencil: S2 (0 open) + L2 Lean-proved + LIR C99 parity.
        s_stencil = (
            Schedule(_k_stencil_3d_7pt, strict_soundness=True)
            .tile(_k_stencil_3d_7pt.z, _k_stencil_3d_7pt.y, 4, 8)
            .interchange(
                _k_stencil_3d_7pt.z.outer,
                _k_stencil_3d_7pt.y.outer,
                _k_stencil_3d_7pt.y.inner,
                _k_stencil_3d_7pt.z.inner,
                _k_stencil_3d_7pt.x,
            )
            .unroll(_k_stencil_3d_7pt.z.inner)
            .simd(_k_stencil_3d_7pt.x)
            .parallel(_k_stencil_3d_7pt.z.outer)
        )
        assert check_basis(s_stencil, checked_by_calls=False).open == ()
        lir_st = lower_schedule_to_lir(s_stencil, certify=True)
        assert verify_lir(lir_st) == []

        fn_st = s_stencil.compile_c(backend="lir")
        rng = np.random.default_rng(41)
        u = rng.standard_normal((14, 18, 22))
        out = np.empty((12, 16, 20))
        fn_st(u=u, out=out)
        ref_st = 0.5 * u[1:-1, 1:-1, 1:-1] + 0.08333333333333333 * (
            u[:-2, 1:-1, 1:-1]
            + u[2:, 1:-1, 1:-1]
            + u[1:-1, :-2, 1:-1]
            + u[1:-1, 2:, 1:-1]
            + u[1:-1, 1:-1, :-2]
            + u[1:-1, 1:-1, 2:]
        )
        assert float(np.max(np.abs(out - ref_st))) < 1e-13

        # 2) GEMM (expand_reduction + split + interchange + fuse + simd + parallel).
        s0 = Schedule(_k_gemm, strict_soundness=True).expand_reduction(
            _k_gemm.c, over=_k_gemm.j
        )
        jz = s0.loops.j_zero
        s_gemm = (
            s0.split(_k_gemm.i, 16)
            .split(jz, 16)
            .split(_k_gemm.j, 16)
            .interchange(
                _k_gemm.i.outer,
                jz.outer,
                _k_gemm.j.outer,
                _k_gemm.i.inner,
                _k_gemm.r,
                jz.inner,
                _k_gemm.j.inner,
            )
            .fuse(jz.outer, _k_gemm.j.outer)
            .simd(_k_gemm.j.inner)
            .parallel(_k_gemm.i.outer)
        )
        assert check_basis(s_gemm, checked_by_calls=False).open == ()
        lir_mm = lower_schedule_to_lir(s_gemm, certify=True)
        assert verify_lir(lir_mm) == []

        fn_mm = s_gemm.compile_c(backend="lir")
        a = rng.standard_normal((25, 19))
        b = rng.standard_normal((19, 27))
        c = np.empty((25, 27))
        fn_mm(a=a, b=b, c=c)
        assert float(np.max(np.abs(c - a @ b))) < 1e-12

        # 3) Negative check: uncertified Lean step is rejected when certify=True.
        s_uncert = (
            Schedule(_k_gemm, strict_soundness=True)
            .tile_sums(_k_gemm.j, 8)
            .parallel(_k_gemm.i)
        )
        with pytest.raises(RuntimeError, match="L2 Lean certification"):
            lower_schedule_to_lir(s_uncert, certify=True)


# ---------------------------------------------------------------------------
# 4. Strict Zero-loopy AST & Fresh-Subprocess Isolation Guards
# ---------------------------------------------------------------------------


class TestZeroLoopyTransformedScheduleIsolation:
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

    def test_static_ast_has_zero_loopy_in_lir_modules(self) -> None:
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
            roots = self._ast_imported_roots(path)
            rel = path.relative_to(REPO_SRC)
            assert "loopy" not in roots, f"Unexpected loopy import in {rel}"

    def test_subprocess_transformed_schedule_lir_c99_runs_without_loopy(
        self, tmp_path: Path
    ) -> None:
        cc = shutil.which("gcc") or shutil.which("clang") or shutil.which("cc")
        if cc is None:
            pytest.skip("No C compiler available")

        env = dict(os.environ)
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = (
            f"{REPO_SRC}{os.pathsep}{existing_pp}" if existing_pp else str(REPO_SRC)
        )
        script = f"""
import ctypes
import subprocess
import sys
from pathlib import Path
import islpy as isl
import lanky.terms as lt
import numpy as np
from lanky.prelude import Real
from loopty.ir.term import Access, ArrType, Stmt, Term
from loopty.ir.lir import emit_c, verify_lir
from loopty.backends.lir_lower import LIRScheduleSpec, lower_schedule_to_lir
from loopty.backends.lir_emitters import LIRTargetAdapter

# Pure Term for 2D affine scale+bias: y[i, j] = 2.0 * x[i, j] + 1.0
x_ij = lt.Subscript(lt.Var("x"), (lt.Var("i"), lt.Var("j")))
term = Term(
    name="tiled_affine_2d",
    params=(
        ("x", ArrType((lt.Var("m"), lt.Var("n")), Real, (False, False))),
        ("y", ArrType((lt.Var("m"), lt.Var("n")), Real, (False, False))),
    ),
    sizes=("m", "n"),
    stmts=(
        Stmt(
            id="S0",
            inames=("i", "j"),
            domain=isl.Set("[m, n] -> {{ [i, j] : 0 <= i < m and 0 <= j < n }}"),
            assignee=Access("y", (lt.Var("i"), lt.Var("j"))),
            expr=lt.Add((lt.Product((2.0, x_ij)), 1.0)),
            kind="assign",
            guard=None,
            where="test",
            order=(0, 0),
        ),
    ),
    post=None,
)

# Polyhedral tiled + interchanged + unrolled + SIMD + OpenMP schedule spec
reindex = isl.Map(
    "[m, n] -> {{ [s, x0, x1] -> [s_, y0, y1, y2, y3] : "
    "s = 0 and s_ = 0 and 0 <= x0 < m and 0 <= x1 < n and "
    "x0 = 4 * y0 + y1 and 0 <= y1 < 4 and "
    "x1 = 8 * y2 + y3 and 0 <= y3 < 8 }}"
)
spec = LIRScheduleSpec(
    term=term,
    layout_coords={{"S0": ("i_outer", "i_inner", "j_outer", "j_inner")}},
    order=("i_outer", "j_outer", "i_inner", "j_inner"),
    domains={{"S0": term.stmts[0].domain}},
    reindex=reindex,
    origin_stmt_ids=("S0",),
    origin_coords={{"S0": ("i", "j")}},
    ordered_stmt_ids=("S0",),
    tags={{"i_outer": "threads", "i_inner": "unr", "j_inner": "lanes"}},
    _strict_soundness=True,
)

# Lower through soundness-gated lower_schedule_to_lir + LIRTargetAdapter
lir = lower_schedule_to_lir(spec)
assert verify_lir(lir) == []
c_src = LIRTargetAdapter("c").compile_schedule(spec)
assert "#pragma omp parallel for" in c_src
assert "#pragma GCC unroll 4" in c_src
assert "#pragma omp simd" in c_src
assert c_src.index("for (int64_t i_outer") < c_src.index("for (int64_t j_outer")
assert c_src.index("for (int64_t j_outer") < c_src.index("for (int64_t i_inner")
assert c_src.index("for (int64_t i_inner") < c_src.index("for (int64_t j_inner")

# Compile with -std=c99 -O3 -Wall -Wextra -Werror and run via ctypes
src_path = Path({str(tmp_path)!r}) / "tiled_affine_2d.c"
so_path = Path({str(tmp_path)!r}) / "tiled_affine_2d.so"
src_path.write_text(c_src, encoding="utf-8")
subprocess.run(
    [{cc!r}, "-std=c99", "-O3", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
     str(src_path), "-o", str(so_path), "-lm"],
    check=True,
)
lib = ctypes.CDLL(str(so_path))
fn = lib.tiled_affine_2d
fn.argtypes = [
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.c_int64,
    ctypes.c_int64,
]
rng = np.random.default_rng(99)
x = rng.standard_normal((19, 27))
y = np.empty_like(x)
fn(
    x.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    y.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    x.shape[0],
    x.shape[1],
)
np.testing.assert_allclose(y, 2.0 * x + 1.0, rtol=1e-14, atol=1e-14)
assert "loopy" not in sys.modules, "loopy was unexpectedly imported!"
"""
        proc = subprocess.run(
            [sys.executable, "-c", script],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, (
            f"zero-loopy subprocess failed:\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
