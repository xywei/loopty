# SPDX-License-Identifier: MIT
"""Tests for Stage U2a: Unified ``@kernel``, Region Addressing & Lineage DAG.

Covers:
1. Math-body anchors: ``with region("...")`` + ``# @label: ...`` (native NumPy
   and compiled C99 parity ``< 1e-13``; ordinary ``# prose comments`` ignored).
2. Sub-``@kernel`` calls inside ``@kernel``: multi-stage whole-array calls with
   body-local intermediates (``Schedule(k).arena_plan()``, ``.fuse_stages()``,
   ``.build_aot()``) and inner-loop subroutine calls (``< 1e-13``).
3. Seamless non-affine & complex lowering behind ``@kernel``: ``while`` loops,
   scalar-carry recurrences, indirect CSR gathers, and ``complex128``/``complex64``
   through ``Schedule(knl) -> stage_gather -> chunk_ragged -> on_region ->
   compile("c", preset="cpu_fast")`` with ZERO ``@lir_kernel`` and ZERO ``loopy``.
4. First-class Region Addressing (explicit anchor, semantic path, structural
   selector + ``AmbiguousRegionError``), Region Lineage DAG (``stage_gather``,
   ``chunk_ragged``, label-based ``fission(..., at="scatter")``, ``fuse``),
   and actionable ``StaleRegionError`` diagnostics.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import loopty
import loopty.ir
from loopty import (
    AmbiguousRegionError,
    Arr,
    Complex,
    Fin,
    Int,
    Nat,
    Real,
    Schedule,
    StaleRegionError,
    kernel,
    region,
)
from loopty.ir.anchors import extract_source_anchors
from loopty.ir.region_lineage import AFFINE_STATUS, NON_AFFINE_STATUS

REPO_SRC = Path(__file__).resolve().parents[1] / "src"


# ---------------------------------------------------------------------------
# 1. No @lir_kernel Decorator & Math-Body Anchors
# ---------------------------------------------------------------------------


def test_no_lir_kernel_decorator_exposed() -> None:
    """LIR stays strictly internal behind @kernel and Schedule (no @lir_kernel)."""
    assert not hasattr(loopty, "lir_kernel")
    assert not hasattr(loopty.ir, "lir_kernel")


def test_anchors_region_and_label_ignore_prose_comments() -> None:
    """``with region(...)`` and ``# @label:`` parse cleanly; prose comments ignored."""

    @kernel
    def anchored_affine(
        n: Nat,
        a: Arr[Fin[n], Real],  # noqa: F821
        b: Arr[Fin[n], Real],  # noqa: F821
        out: Arr[Fin[n], Real],  # noqa: F821
    ) -> None:
        # Ordinary prose comment explaining the math must be ignored.
        # label: not_an_anchor_without_at
        # @note: also_not_a_label
        with region("m2l_core"):
            for i in Fin[n]:
                # Another ordinary comment inside the loop.
                # @label: scale_add
                out[i] = 2.5 * a[i] - 0.75 * b[i]

    anchors = extract_source_anchors(anchored_affine)
    assert [r.name for r in anchors.regions] == ["m2l_core"]
    assert [lb.name for lb in anchors.labels] == ["scale_add"]
    assert anchors.all_names == ("m2l_core", "scale_add")

    # Native NumPy execution (zero-overhead no-op context manager).
    rng = np.random.default_rng(7)
    n = 32
    a = rng.standard_normal(n)
    b = rng.standard_normal(n)
    out_native = np.zeros(n)
    anchored_affine(n, a, b, out_native)
    np.testing.assert_allclose(out_native, 2.5 * a - 0.75 * b, atol=1e-14, rtol=1e-14)

    # Pure affine @kernel still takes Term -> Schedule path with explicit region handle!
    sched = Schedule(anchored_affine)
    assert not sched._is_lir_backed()
    reg = sched.region("m2l_core")
    assert reg.id == "m2l_core"
    assert reg.is_affine is True
    assert reg.status == AFFINE_STATUS
    assert reg.outputs == ("out",)
    assert "scale_add" in reg.labels
    assert "m2l_core" in sched.show_regions()

    # Compiled C99 execution matches native NumPy < 1e-13.
    fn = sched.compile("c", preset="cpu_fast")
    out_c = np.zeros(n)
    fn(n, a, b, out_c)
    np.testing.assert_allclose(out_c, out_native, atol=1e-13, rtol=1e-13)


# ---------------------------------------------------------------------------
# 2. Sub-@kernel Calls Inside @kernel (Multi-Stage + Inner-Loop Subroutines)
# ---------------------------------------------------------------------------


def test_multistage_subkernel_arena_plan_fuse_and_build_aot(tmp_path: Path) -> None:
    """Multi-stage @kernel with body-local intermediates: arena, fuse, AOT."""

    @kernel
    def stage_shift(
        n: Nat,
        x: Arr[Fin[n], Real],  # noqa: F821
        out: Arr[Fin[n], Real],  # noqa: F821
    ) -> None:
        for i in Fin[n]:
            out[i] = 2.0 * x[i] + 1.0

    @kernel
    def stage_square(
        n: Nat,
        x: Arr[Fin[n], Real],  # noqa: F821
        out: Arr[Fin[n], Real],  # noqa: F821
    ) -> None:
        for i in Fin[n]:
            out[i] = x[i] * x[i]

    @kernel
    def stage_scale(
        n: Nat,
        x: Arr[Fin[n], Real],  # noqa: F821
        out: Arr[Fin[n], Real],  # noqa: F821
    ) -> None:
        for i in Fin[n]:
            out[i] = 0.5 * x[i] - 3.0

    @kernel
    def three_stage_pipe(
        n: Nat,
        x: Arr[Fin[n], Real],  # noqa: F821
        out: Arr[Fin[n], Real],  # noqa: F821
    ) -> None:
        t1: Arr[Fin[n], Real]  # noqa: F821
        t2: Arr[Fin[n], Real]  # noqa: F821
        stage_shift(n, x, t1)  # noqa: F821
        stage_square(n, t1, t2)  # noqa: F821
        stage_scale(n, t2, out)  # noqa: F821

    rng = np.random.default_rng(11)
    n = 64
    x = rng.standard_normal(n)
    out_native = np.zeros(n)
    three_stage_pipe(n, x, out_native)
    expected = 0.5 * ((2.0 * x + 1.0) ** 2) - 3.0
    np.testing.assert_allclose(out_native, expected, atol=1e-13, rtol=1e-13)

    # Multi-stage Schedule exposes regions by called sub-@kernel name!
    sched = Schedule(three_stage_pipe)
    reg_names = [r.id for r in sched.regions()]
    assert reg_names == ["stage_shift", "stage_square", "stage_scale"]
    assert sched.region(writes="t1").id == "stage_shift"
    assert sched.region(writes="t2").id == "stage_square"
    assert sched.region(writes="out").id == "stage_scale"

    # Liveness-colored zero-malloc arena_plan() over t1 (0..1) and t2 (1..2).
    plan = sched.arena_plan(sizes={"n": n})
    assert plan.verify_disjoint() is True
    assert set(plan.allocations.keys()) == {"t1", "t2"}
    assert plan.liveness["t1"] == (0, 1)
    assert plan.liveness["t2"] == (1, 2)
    assert plan.arena_bytes >= 2 * n * 8

    # Checked producer-consumer fusion via fuse_stages() + lineage recording.
    fused = sched.fuse_stages("stage_shift", "stage_square", group_axis=None)
    lin = fused.region_lineage()
    assert len(lin.edges) == 1
    assert lin.edges[0].transform == "fuse"
    assert lin.edges[0].parents == ("stage_shift", "stage_square")
    assert lin.edges[0].children == ("stage_shift+stage_square",)

    fn_fused = fused.compile("c", preset="cpu_fast")
    out_fused = np.zeros(n)
    fn_fused(n, x, out_fused)
    np.testing.assert_allclose(out_fused, out_native, atol=1e-13, rtol=1e-13)

    # Schedule.build_aot() -> native .so + manifest, loaded and verified < 1e-13!
    aot_dir = tmp_path / "aot_native"
    art = sched.build_aot(
        name="u2a_pipe_lib",
        output_dir=aot_dir,
        target="native",
        openmp=False,
    )
    lib = art.load(verify_sha256=True)
    out_aot = np.zeros(n)
    lib.three_stage_pipe(n=n, x=x, out=out_aot)
    np.testing.assert_allclose(out_aot, out_native, atol=1e-13, rtol=1e-13)

    # Schedule.build_aot(target="wasm") refuses dynamic-extent stack VLAs (t1/t2)
    # on freestanding WASM and succeeds on kernels without dynamic stack allocs.
    from loopty.backends.lir_emitters.common import LIRCapabilityError

    with pytest.raises(LIRCapabilityError, match="dynamic extent"):
        sched.build_aot(
            name="u2a_pipe_wasm_dyn",
            output_dir=tmp_path / "aot_wasm_dyn",
            target="wasm",
        )

    wasm_dir = tmp_path / "aot_wasm"
    wasm_art = Schedule(stage_shift).build_aot(
        name="u2a_pipe_wasm",
        output_dir=wasm_dir,
        target="wasm",
    )
    assert wasm_art.wasm_c_path is not None and wasm_art.wasm_c_path.is_file()


def test_multistage_arena_plan_reuses_disjoint_buffers() -> None:
    """Non-overlapping intermediates share bytes (same color, offset 0, savings > 0)."""

    @kernel
    def s1(n: Nat, x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]) -> None:  # noqa: F821
        for i in Fin[n]:
            y[i] = x[i] + 1.0

    @kernel
    def s2(n: Nat, x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]) -> None:  # noqa: F821
        for i in Fin[n]:
            y[i] = 2.0 * x[i]

    @kernel
    def s3(n: Nat, x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]) -> None:  # noqa: F821
        for i in Fin[n]:
            y[i] = x[i] - 3.0

    @kernel
    def s4(n: Nat, x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]) -> None:  # noqa: F821
        for i in Fin[n]:
            y[i] = x[i] * x[i]

    @kernel
    def four_stage(
        n: Nat,
        x: Arr[Fin[n], Real],  # noqa: F821
        out: Arr[Fin[n], Real],  # noqa: F821
    ) -> None:
        a: Arr[Fin[n], Real]  # noqa: F821
        b: Arr[Fin[n], Real]  # noqa: F821
        c: Arr[Fin[n], Real]  # noqa: F821
        s1(n, x, a)  # noqa: F821
        s2(n, a, b)  # noqa: F821
        s3(n, b, c)  # noqa: F821
        s4(n, c, out)  # noqa: F821

    plan = Schedule(four_stage).arena_plan(sizes={"n": 128})
    assert plan.verify_disjoint() is True
    assert plan.liveness["a"] == (0, 1)
    assert plan.liveness["b"] == (1, 2)
    assert plan.liveness["c"] == (2, 3)
    # `a` (0..1) and `c` (2..3) are disjoint -> must reuse the same byte offset!
    assert plan.offsets["a"] == plan.offsets["c"]
    assert plan.colors["a"] == plan.colors["c"]
    assert plan.savings_bytes > 0


def test_array_returning_subkernel_calls_and_inner_loop_subroutine() -> None:
    """Whole-array return-value sub-@kernel calls AND inner-loop subroutine calls."""

    @kernel
    def poly_eval(u: Real, v: Real) -> Real:
        return u * u + 3.0 * v - 0.5

    @kernel(non_polyhedral=True)
    def inner_subroutine_with_while(
        n: Nat,
        max_it: Int,
        a: Arr[Fin[n], Real],  # noqa: F821
        b: Arr[Fin[n], Real],  # noqa: F821
        out: Arr[Fin[n], Real],  # noqa: F821
    ) -> None:
        for i in Fin[n]:
            acc = a[i]
            it = 0
            while it < max_it:
                acc = 0.5 * poly_eval(acc, b[i])
                it += 1
            out[i] = acc

    rng = np.random.default_rng(19)
    n = 24
    a = rng.uniform(-0.5, 0.5, size=n)
    b = rng.uniform(-0.2, 0.2, size=n)
    out_native = np.zeros(n)
    inner_subroutine_with_while(n, 4, a, b, out_native)

    sched = Schedule(inner_subroutine_with_while)
    assert sched._is_lir_backed()
    assert any(c.name == "poly_eval" for c in sched.callees)
    fn = sched.compile("c", preset="cpu_fast")
    out_c = np.zeros(n)
    fn(n, 4, a, b, out_c)
    np.testing.assert_allclose(out_c, out_native, atol=1e-13, rtol=1e-13)

    # Whole-array return-value style: `tmp = k1(n, x); k2(n, tmp, out)`
    @kernel
    def k_double(n: Nat, x: Arr[Fin[n], Real]) -> Arr[Fin[n], Real]:  # noqa: F821
        res: Arr[Fin[n], Real]  # noqa: F821
        for i in Fin[n]:
            res[i] = 2.0 * x[i] + 1.0  # noqa: F821
        return res  # noqa: F821

    @kernel
    def k_finish(
        n: Nat,
        src: Arr[Fin[n], Real],  # noqa: F821
        out: Arr[Fin[n], Real],  # noqa: F821
    ) -> None:
        for i in Fin[n]:
            out[i] = src[i] * src[i]

    @kernel
    def caller_ret_style(
        n: Nat,
        x: Arr[Fin[n], Real],  # noqa: F821
        out: Arr[Fin[n], Real],  # noqa: F821
    ) -> None:
        tmp = k_double(n, x)
        k_finish(n, tmp, out)

    out_ret_native = np.zeros(n)
    caller_ret_style(n, a, out_ret_native)
    np.testing.assert_allclose(
        out_ret_native, (2.0 * a + 1.0) ** 2, atol=1e-13, rtol=1e-13
    )

    sched_ret = Schedule(caller_ret_style)
    plan_ret = sched_ret.arena_plan(sizes={"n": n})
    assert "tmp" in plan_ret.allocations
    assert plan_ret.verify_disjoint() is True
    fn_ret = sched_ret.compile("c", preset="cpu_fast")
    out_ret_c = np.zeros(n)
    fn_ret(n, a, out_ret_c)
    np.testing.assert_allclose(out_ret_c, out_ret_native, atol=1e-13, rtol=1e-13)


# ---------------------------------------------------------------------------
# 3. Seamless Non-Affine, while, Scalar-Carry Recurrence & complex128 @kernel
# ---------------------------------------------------------------------------


def test_unified_kernel_csr_gather_while_recurrence_and_complex128() -> None:
    """Unified @kernel handles CSR gather, while, scalar recurrence, complex128."""

    # (A) Indirect CSR gather inside `with region("csr_core"):`
    @kernel(non_polyhedral=True)
    def csr_spmm_kernel(
        n_rows: Nat,
        n_cols: Nat,
        nnz: Nat,
        k: Nat,
        y: Arr[Fin[n_rows], Fin[k], Real],  # noqa: F821
        row_ptr: Arr[Fin[n_rows + 1], Int],  # noqa: F821
        col_idx: Arr[Fin[nnz], Int],  # noqa: F821
        vals: Arr[Fin[nnz], Real],  # noqa: F821
        b_mat: Arr[Fin[n_cols], Fin[k], Real],  # noqa: F821
    ) -> None:
        for row in Fin[n_rows]:
            row_start = row_ptr[row]
            row_end = row_ptr[row + 1]
            with region("csr_core"):
                for p in range(row_start, row_end):
                    for j in Fin[k]:
                        y[row, j] += vals[p] * b_mat[col_idx[p], j]

    rng = np.random.default_rng(42)
    n_rows, n_cols, k = 12, 16, 8
    row_lengths = rng.integers(0, 7, size=n_rows, dtype=np.int64)
    row_ptr = np.zeros(n_rows + 1, dtype=np.int64)
    row_ptr[1:] = np.cumsum(row_lengths)
    nnz = int(row_ptr[-1])
    col_idx = rng.integers(0, n_cols, size=nnz, dtype=np.int64)
    vals = rng.standard_normal(nnz)
    b_mat = rng.standard_normal((n_cols, k))

    y_native = np.zeros((n_rows, k), dtype=np.float64)
    csr_spmm_kernel(n_rows, n_cols, nnz, k, y_native, row_ptr, col_idx, vals, b_mat)

    s0 = Schedule(csr_spmm_kernel)
    assert s0.region("csr_core").status == NON_AFFINE_STATUS
    s1 = s0.stage_gather("csr_core", "b_mat", into="b_buf")
    s2 = s1.chunk_ragged("csr_core.compute", 4)
    s3 = s2.on_region(
        "csr_core.compute.main_tile",
        lambda s: s.unroll(s.dp).split(s.j, 4).vectorize(s.j.inner, 4),
    )
    fn_csr = s3.compile("c", preset="cpu_fast")
    y_c = np.zeros((n_rows, k), dtype=np.float64)
    fn_csr(
        n_rows=n_rows,
        n_cols=n_cols,
        nnz=nnz,
        k=k,
        y=y_c,
        row_ptr=row_ptr,
        col_idx=col_idx,
        vals=vals,
        b_mat=b_mat,
    )
    np.testing.assert_allclose(y_c, y_native, atol=1e-13, rtol=1e-13)

    # (B) Scalar-carry recurrence (3-term Legendre recurrence with tuple shift)
    @kernel(non_polyhedral=True)
    def legendre_eval(
        n: Nat,
        order: Int,
        t_arr: Arr[Fin[n], Real],  # noqa: F821
        out: Arr[Fin[n], Real],  # noqa: F821
    ) -> None:
        for i in Fin[n]:
            t = t_arr[i]
            p0 = 1.0
            p1 = t
            for ell in range(2, order + 1):
                p2 = ((2.0 * ell - 1.0) * t * p1 - (ell - 1.0) * p0) / ell
                p0, p1 = p1, p2
            out[i] = p1

    t_vals = np.linspace(-1.0, 1.0, 33)
    leg_native = np.zeros_like(t_vals)
    legendre_eval(len(t_vals), 7, t_vals, leg_native)

    fn_leg = Schedule(legendre_eval).compile("c", preset="cpu_fast")
    leg_c = np.zeros_like(t_vals)
    fn_leg(len(t_vals), 7, t_vals, leg_c)
    np.testing.assert_allclose(leg_c, leg_native, atol=1e-13, rtol=1e-13)

    # (C) Complex128 kernel with phase-shift + conj + while convergence
    @kernel(non_polyhedral=True)
    def complex_phase_kernel(
        n: Nat,
        k_wave: Real,
        z_in: Arr[Fin[n], Complex],  # noqa: F821
        r_dist: Arr[Fin[n], Real],  # noqa: F821
        z_out: Arr[Fin[n], Complex],  # noqa: F821
    ) -> None:
        for i in Fin[n]:
            phase = np.exp(1j * (k_wave * r_dist[i]))
            acc = np.conj(z_in[i]) * phase
            it = 0
            while it < 3:
                acc = acc + 0.25 * (acc * phase)
                it += 1
            z_out[i] = acc

    z_in = (rng.standard_normal(n_cols) + 1j * rng.standard_normal(n_cols)).astype(
        np.complex128
    )
    r_dist = rng.uniform(0.1, 2.0, size=n_cols)
    z_native = np.zeros(n_cols, dtype=np.complex128)
    complex_phase_kernel(n_cols, 3.5, z_in, r_dist, z_native)

    fn_cplx = Schedule(complex_phase_kernel).compile("c", preset="cpu_fast")
    z_c = np.zeros(n_cols, dtype=np.complex128)
    fn_cplx(n_cols, 3.5, z_in, r_dist, z_c)
    np.testing.assert_allclose(z_c, z_native, atol=1e-13, rtol=1e-13)


# ---------------------------------------------------------------------------
# 4. Region Addressing Modes, Region Lineage DAG, Label Fission & Stale Errors
# ---------------------------------------------------------------------------


def test_region_addressing_lineage_dag_label_fission_and_stale_errors() -> None:
    """Explicit, semantic path, structural selector, Ambiguous/Stale errors, fission."""

    # (A) Semantic path + structural selector + AmbiguousRegionError
    @kernel
    def two_islands(
        n: Nat,
        x: Arr[Fin[n], Real],  # noqa: F821
        y1: Arr[Fin[n], Real],  # noqa: F821
        y2: Arr[Fin[n], Real],  # noqa: F821
    ) -> None:
        for i in Fin[n]:
            y1[i] = x[i] + 1.0
        for i in Fin[n]:
            y2[i] = x[i] * 2.0

    sched_two = Schedule(two_islands)
    # Semantic path mode:
    r1 = sched_two.region("i:y1")
    r2 = sched_two.region("i_0:y2")
    assert r1.outputs == ("y1",)
    assert r2.outputs == ("y2",)
    # Structural selector mode (unique):
    assert sched_two.region(writes="y1").id == r1.id
    assert sched_two.region(writes="y2").id == r2.id
    # Structural selector mode (ambiguous -> AmbiguousRegionError!):
    with pytest.raises(AmbiguousRegionError) as amb_exc:
        sched_two.region(reads="x")
    assert len(amb_exc.value.matches) == 2

    # (B) Lineage DAG: core -> (core.gather, core.compute) -> (main_tile, tail)
    @kernel(non_polyhedral=True)
    def csr_lineage_demo(
        n_rows: Nat,
        n_cols: Nat,
        nnz: Nat,
        k: Nat,
        out: Arr[Fin[n_rows], Fin[k], Real],  # noqa: F821
        row_ptr: Arr[Fin[n_rows + 1], Int],  # noqa: F821
        col_idx: Arr[Fin[nnz], Int],  # noqa: F821
        vals: Arr[Fin[nnz], Real],  # noqa: F821
        b_mat: Arr[Fin[n_cols], Fin[k], Real],  # noqa: F821
    ) -> None:
        for row in Fin[n_rows]:
            rs = row_ptr[row]
            re_ = row_ptr[row + 1]
            with region("core"):
                for p in range(rs, re_):
                    for j in Fin[k]:
                        out[row, j] += vals[p] * b_mat[col_idx[p], j]

    s0 = Schedule(csr_lineage_demo)
    assert s0.region("core").status == NON_AFFINE_STATUS
    assert s0.region("core").semantic_path == "row/p/j:out"
    assert s0.region("row/p/j:out").id == "core"
    assert s0.region(loop="j", writes="out").id == "core"

    s1 = s0.stage_gather("core", "b_mat", into="b_buf")
    lin1 = s1.region_lineage()
    assert len(lin1.edges) == 1
    assert lin1.edges[0].parents == ("core",)
    assert lin1.edges[0].children == ("core.gather", "core.compute")
    assert s1.region("core.gather").status == NON_AFFINE_STATUS
    assert s1.region("core.compute").status == AFFINE_STATUS

    # Stale handle `"core"` after `stage_gather` -> crisp StaleRegionError!
    with pytest.raises(StaleRegionError) as stale1:
        s1.region("core")
    msg1 = str(stale1.value)
    assert "core.gather" in msg1 and NON_AFFINE_STATUS in msg1
    assert "core.compute" in msg1 and AFFINE_STATUS in msg1
    assert stale1.value.stale_id == "core"
    assert stale1.value.transform == "stage_gather"

    # Also raises StaleRegionError when passed to on_region("core", ...)!
    with pytest.raises(StaleRegionError):
        s1.on_region("core", lambda s: s)

    # Chunk `core.compute` -> (core.compute.main_tile, core.compute.tail)
    s2 = s1.chunk_ragged("core.compute", 4)
    lin2 = s2.region_lineage()
    assert len(lin2.edges) == 2
    assert lin2.edges[1].parents == ("core.compute",)
    assert lin2.edges[1].children == (
        "core.compute.main_tile",
        "core.compute.tail",
    )
    assert s2.region("core.compute.main_tile").status == AFFINE_STATUS
    assert "core.compute.main_tile" in s2.show_regions()
    assert "core.compute.tail" in s2.show_regions()

    # Transitive stale handle `"core"` reports all current active descendants!
    with pytest.raises(StaleRegionError) as stale2:
        s2.region("core")
    msg2 = str(stale2.value)
    assert "core.gather" in msg2
    assert "core.compute.main_tile" in msg2
    assert "core.compute.tail" in msg2

    # (C) Label-based fission: `sched.fission("i", at="scatter")`
    @kernel(non_polyhedral=True)
    def mixed_leaf_scatter(
        n: Nat,
        m: Nat,
        tmp: Arr[Fin[n], Real],  # noqa: F821
        out: Arr[Fin[m], Real],  # noqa: F821
        a: Arr[Fin[n], Real],  # noqa: F821
        b: Arr[Fin[n], Real],  # noqa: F821
        target_idx: Arr[Fin[n], Int],  # noqa: F821
    ) -> None:
        # Ordinary prose comment should never create a region handle.
        for i in Fin[n]:
            tmp[i] = a[i] + 2.0 * b[i]
            # @label: scatter
            out[target_idx[i]] += tmp[i]

    rng = np.random.default_rng(123)
    n, m = 40, 10
    a = rng.standard_normal(n)
    b = rng.standard_normal(n)
    target_idx = rng.integers(0, m, size=n, dtype=np.int64)

    tmp_ref = np.zeros(n)
    out_ref = np.zeros(m)
    mixed_leaf_scatter(n, m, tmp_ref, out_ref, a, b, target_idx)

    sf0 = Schedule(mixed_leaf_scatter)
    sf1 = sf0.fission("i", at="scatter")
    lin_f = sf1.region_lineage()
    assert lin_f.edges[-1].transform == "fission"
    assert lin_f.edges[-1].children == ("i.0", "i.1")
    assert sf1.region("i.0").status == AFFINE_STATUS
    assert sf1.region("i.1").status == NON_AFFINE_STATUS

    # Optimize the newly isolated affine half via on_region and verify C99 parity!
    sf2 = sf1.on_region("i.0", lambda s: s.split(s.i, 4).vectorize(s.i.inner, 4))
    fn_fiss = sf2.compile("c", preset="cpu_fast")
    tmp_c = np.zeros(n)
    out_c = np.zeros(m)
    fn_fiss(n, m, tmp_c, out_c, a, b, target_idx)
    np.testing.assert_allclose(tmp_c, tmp_ref, atol=1e-13, rtol=1e-13)
    np.testing.assert_allclose(out_c, out_ref, atol=1e-13, rtol=1e-13)

    # (D) Fuse two adjacent LIR loops -> lineage edge (a, b) -> a+b
    @kernel(non_polyhedral=True)
    def two_while_then_loops(
        n: Nat,
        x: Arr[Fin[n], Real],  # noqa: F821
        y: Arr[Fin[n], Real],  # noqa: F821
        z: Arr[Fin[n], Real],  # noqa: F821
    ) -> None:
        it = 0
        while it < 1:
            it += 1
        with region("a"):
            for i in Fin[n]:
                y[i] = x[i] + 1.0
        with region("b"):
            for j in Fin[n]:
                z[j] = y[j] * 3.0

    su0 = Schedule(two_while_then_loops)
    su1 = su0.fuse("a", "b")
    assert su1.region_lineage().edges[-1].parents == ("a", "b")
    assert su1.region_lineage().edges[-1].children == ("a+b",)
    assert su1.region("a+b").status == AFFINE_STATUS
    with pytest.raises(StaleRegionError) as st_fuse:
        su1.region("a")
    assert "a+b" in str(st_fuse.value)


# ---------------------------------------------------------------------------
# 5. Subprocess Zero-loopy Isolation Test (`sys.modules['loopy'] = None`)
# ---------------------------------------------------------------------------


def test_zero_loopy_subprocess_end_to_end(tmp_path: Path) -> None:
    """Full U2a workflow executes with ``sys.modules['loopy'] = None``."""
    probe = f"""
from __future__ import annotations
import sys
sys.modules["loopy"] = None

from pathlib import Path
import numpy as np
import loopty
from loopty import (
    Arr, Complex, Fin, Int, Nat, Real, Schedule, StaleRegionError, kernel, region
)

assert not hasattr(loopty, "lir_kernel")

@kernel(non_polyhedral=True)
def csr_complex_while(
    n_rows: Nat,
    n_cols: Nat,
    nnz: Nat,
    k: Nat,
    y: Arr[Fin[n_rows], Fin[k], Real],
    row_ptr: Arr[Fin[n_rows + 1], Int],
    col_idx: Arr[Fin[nnz], Int],
    vals: Arr[Fin[nnz], Real],
    b_mat: Arr[Fin[n_cols], Fin[k], Real],
) -> None:
    it = 0
    while it < 1:
        for row in Fin[n_rows]:
            rs = row_ptr[row]
            re_ = row_ptr[row + 1]
            with region("core"):
                for p in range(rs, re_):
                    for j in Fin[k]:
                        y[row, j] += vals[p] * b_mat[col_idx[p], j]
        it += 1

@kernel(non_polyhedral=True)
def cplx_k(
    n: Nat,
    z: Arr[Fin[n], Complex],
    out: Arr[Fin[n], Complex],
) -> None:
    for i in Fin[n]:
        it = 0
        acc = np.conj(z[i]) * np.exp(1j * 0.25)
        while it < 2:
            acc = acc * 0.5 + z[i]
            it += 1
        out[i] = acc

@kernel
def s1(n: Nat, x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]) -> None:
    for i in Fin[n]:
        out[i] = x[i] + 2.0

@kernel
def s2(n: Nat, x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]) -> None:
    for i in Fin[n]:
        out[i] = x[i] * 3.0

@kernel
def multi(n: Nat, x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]) -> None:
    tmp: Arr[Fin[n], Real]
    s1(n, x, tmp)
    s2(n, tmp, out)

# 1. CSR + while + region lineage + stage_gather + chunk_ragged + on_region + compile
rng = np.random.default_rng(7)
n_rows, n_cols, k = 6, 8, 8
row_ptr = np.array([0, 3, 5, 10, 10, 14, 19], dtype=np.int64)
nnz = int(row_ptr[-1])
col_idx = rng.integers(0, n_cols, size=nnz, dtype=np.int64)
vals = rng.standard_normal(nnz)
b_mat = rng.standard_normal((n_cols, k))
y_ref = np.zeros((n_rows, k))
csr_complex_while(n_rows, n_cols, nnz, k, y_ref, row_ptr, col_idx, vals, b_mat)

s = (
    Schedule(csr_complex_while)
    .stage_gather("core", "b_mat", into="b_buf")
    .chunk_ragged("core.compute", 4)
    .on_region("core.compute.main_tile", lambda rs: rs.unroll(rs.dp))
)
try:
    s.region("core")
    raise AssertionError("expected StaleRegionError")
except StaleRegionError as exc:
    assert "core.compute.main_tile" in str(exc)

fn = s.compile("c", preset="cpu_fast")
y_c = np.zeros((n_rows, k))
fn(n_rows, n_cols, nnz, k, y_c, row_ptr, col_idx, vals, b_mat)
np.testing.assert_allclose(y_c, y_ref, atol=1e-13, rtol=1e-13)

# 2. complex128 kernel
z = (rng.standard_normal(8) + 1j * rng.standard_normal(8)).astype(np.complex128)
z_ref = np.zeros(8, dtype=np.complex128)
cplx_k(8, z, z_ref)
fn_z = Schedule(cplx_k).compile("c", preset="cpu_fast")
z_c = np.zeros(8, dtype=np.complex128)
fn_z(8, z, z_c)
np.testing.assert_allclose(z_c, z_ref, atol=1e-13, rtol=1e-13)

# 3. Multi-stage arena_plan + build_aot with zero loopy!
ms = Schedule(multi)
plan = ms.arena_plan(sizes={{"n": 16}})
assert plan.verify_disjoint() is True
art = ms.build_aot(
    name="z_multi",
    output_dir=Path({str(tmp_path)!r}),
    target="native",
    openmp=False,
)
lib = art.load(verify_sha256=True)
x = rng.standard_normal(16)
out_aot = np.zeros(16)
lib.multi(n=16, x=x, out=out_aot)
np.testing.assert_allclose(out_aot, (x + 2.0) * 3.0, atol=1e-13, rtol=1e-13)

assert sys.modules.get("loopy") is None
print("ZERO_LOOPY_U2A_OK")
"""
    probe_file = tmp_path / "probe_u2a.py"
    probe_file.write_text(probe, encoding="utf-8")
    env = dict(**__import__("os").environ)
    env["PYTHONPATH"] = str(REPO_SRC)
    proc = subprocess.run(
        [sys.executable, str(probe_file)],
        capture_output=True,
        text=True,
        env=env,
    )
    assert proc.returncode == 0, (
        f"Zero-loopy subprocess failed (exit {proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    assert "ZERO_LOOPY_U2A_OK" in proc.stdout
