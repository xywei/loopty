# SPDX-License-Identifier: MIT
"""End-to-end tests for Loopty v0.19.0 Workstream B:

1. Safe-by-default ``@kernel`` (strictly polyhedral) + explicit
   ``@kernel(non_polyhedral=True)`` opt-in + Rust-style ``NonPolyhedralError``.
2. Multi-layer ``LIRSchedule`` & ``Schedule`` transforms:
   ``schedule_dynamic``, ``double_buffer``, ``overlap_comm``, ``split_roles``.
3. Hierarchical nested ``Region`` paths (``"outer/inner"``) with full
   Region Lineage DAG tracking (``AmbiguousRegionError``, ``StaleRegionError``).
4. Smoke prototypes for all 4 RFC multi-layer killer applications:
   - MPI halo overlap (``overlap_comm``)
   - OMG-BIE V-cycle + CSR smoother (nested regions + stage_gather + chunk_ragged)
   - Per-panel adaptive Newton ``while`` + polyhedral quadrature helper
   - Warp-role producer/consumer split (``double_buffer`` + ``split_roles``)
"""

from __future__ import annotations

import numpy as np
import pytest
from lanky.ledger import Status

import loopty
import loopty.ir
from loopty import (
    AmbiguousRegionError,
    Arr,
    DisjointWriteContract,
    Fin,
    Int,
    LIRSchedule,
    LIRTransformError,
    Nat,
    NonPolyhedralError,
    Real,
    Schedule,
    StaleRegionError,
    TraceError,
    kernel,
    region,
)
from loopty.ir.lir import (
    F64,
    I64,
    AddressSpace,
    LIRAffineRegion,
    LIRAlloc,
    LIRBarrier,
    LIRBinary,
    LIRConst,
    LIRFor,
    LIRKernel,
    LIRLoad,
    LIRParam,
    LIRStore,
    LIRVar,
    emit_c,
    verify_lir,
)
from loopty.ir.region_lineage import AFFINE_STATUS, NON_AFFINE_STATUS

# ---------------------------------------------------------------------------
# 1. Safe-by-Default @kernel vs @kernel(non_polyhedral=True)
# ---------------------------------------------------------------------------


def test_non_polyhedral_error_exports_and_hierarchy() -> None:
    """``NonPolyhedralError`` subclasses ``TraceError`` and is exported cleanly."""
    assert issubclass(NonPolyhedralError, TraceError)
    assert loopty.NonPolyhedralError is NonPolyhedralError
    assert loopty.ir.NonPolyhedralError is NonPolyhedralError
    assert "NonPolyhedralError" in loopty.__all__

    with pytest.raises(TypeError, match="non_polyhedral"):
        @kernel(non_polyhedral="yes")  # type: ignore[arg-type]
        def _bad_flag(n: Nat, x: Arr[Fin[n], Real]) -> None:  # noqa: F821
            for i in Fin[n]:
                x[i] = 0.0


def test_plain_kernel_accepts_quasi_affine_and_static_composition() -> None:
    """Plain ``@kernel`` accepts ``Fin[n]``, ``// 4``, ``% 8``, triangular, calls."""

    @kernel
    def quasi_affine_ops(
        n: Nat,
        a: Arr[Fin[n], Real],  # noqa: F821
        out: Arr[Fin[n], Real],  # noqa: F821
    ) -> None:
        for i in Fin[n]:
            out[i] = a[i // 4] + 0.5 * a[i % 8]

    assert quasi_affine_ops.non_polyhedral is False
    rng = np.random.default_rng(1)
    n = 32
    a = rng.standard_normal(n)
    out_ref = np.zeros(n)
    quasi_affine_ops(n, a, out_ref)

    fn = Schedule(quasi_affine_ops).compile("c", preset="cpu_fast")
    out_c = np.zeros(n)
    fn(n, a, out_c)
    np.testing.assert_allclose(out_c, out_ref, atol=1e-13, rtol=1e-13)

    # Triangular loop `for j in Fin[i]:` is strictly polyhedral.
    @kernel
    def triangular_prefix(
        n: Nat,
        mat: Arr[Fin[n], Fin[n], Real],  # noqa: F821
        out: Arr[Fin[n], Fin[n], Real],  # noqa: F821
    ) -> None:
        for i in Fin[n]:
            for j in Fin[i]:
                out[i, j] = 2.0 * mat[i, j] + 1.0

    assert triangular_prefix.non_polyhedral is False
    mat = rng.standard_normal((8, 8))
    tri_ref = np.zeros((8, 8))
    triangular_prefix(8, mat, tri_ref)
    tri_c = np.zeros((8, 8))
    Schedule(triangular_prefix).compile("c", preset="cpu_fast")(8, mat, tri_c)
    np.testing.assert_allclose(tri_c, tri_ref, atol=1e-13, rtol=1e-13)

    # Plain @kernel calling another plain @kernel (static affine composition).
    @kernel
    def step_a(n: Nat, x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]) -> None:  # noqa: F821
        for i in Fin[n]:
            y[i] = x[i] + 1.0

    @kernel
    def step_b(n: Nat, x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]) -> None:  # noqa: F821
        for i in Fin[n]:
            y[i] = 3.0 * x[i]

    @kernel
    def affine_dag(
        n: Nat,
        x: Arr[Fin[n], Real],  # noqa: F821
        out: Arr[Fin[n], Real],  # noqa: F821
    ) -> None:
        mid: Arr[Fin[n], Real]  # noqa: F821
        step_a(n, x, mid)  # noqa: F821
        step_b(n, mid, out)  # noqa: F821

    assert affine_dag.non_polyhedral is False
    dag_c = np.zeros(n)
    Schedule(affine_dag).compile("c", preset="cpu_fast")(n, a, dag_c)
    np.testing.assert_allclose(dag_c, 3.0 * (a + 1.0), atol=1e-13, rtol=1e-13)


def test_plain_kernel_rejects_while_csr_indirect_and_nonpoly_callee() -> None:
    """Plain ``@kernel`` refuses while, CSR bounds, indirect index, non-poly callee."""

    # 1. `while` loop
    @kernel
    def bad_while(
        n: Nat,
        x: Arr[Fin[n], Real],  # noqa: F821
        out: Arr[Fin[n], Real],  # noqa: F821
    ) -> None:
        for i in Fin[n]:
            acc = x[i]
            it = 0
            while it < 4:
                acc = 0.5 * acc + 1.0
                it += 1
            out[i] = acc

    with pytest.raises(NonPolyhedralError) as exc_while:
        Schedule(bad_while)
    msg_w = str(exc_while.value)
    assert exc_while.value.construct == "while"
    assert exc_while.value.lineno is not None
    assert "error[non-polyhedral]" in msg_w
    assert "@kernel(non_polyhedral=True)" in msg_w
    assert "bad_while" in msg_w

    # 2. Data-dependent CSR / ragged loop bound `range(rowptr[i], rowptr[i+1])`
    @kernel
    def bad_csr_bound(
        n: Nat,
        nnz: Nat,
        rowptr: Arr[Fin[n + 1], Int],  # noqa: F821
        vals: Arr[Fin[nnz], Real],  # noqa: F821
        out: Arr[Fin[n], Real],  # noqa: F821
    ) -> None:
        for i in Fin[n]:
            for p in range(rowptr[i], rowptr[i + 1]):
                out[i] += vals[p]

    with pytest.raises(NonPolyhedralError) as exc_csr:
        Schedule(bad_csr_bound)
    msg_c = str(exc_csr.value)
    assert exc_csr.value.construct == "ragged_bound"
    assert "rowptr" in msg_c
    assert "@kernel(non_polyhedral=True)" in msg_c

    # 3. Indirect data-dependent array index `a[idx[i]]`
    @kernel
    def bad_indirect(
        n: Nat,
        m: Nat,
        a: Arr[Fin[m], Real],  # noqa: F821
        idx: Arr[Fin[n], Int],  # noqa: F821
        out: Arr[Fin[n], Real],  # noqa: F821
    ) -> None:
        for i in Fin[n]:
            out[i] = a[idx[i]]

    with pytest.raises(NonPolyhedralError) as exc_ind:
        Schedule(bad_indirect)
    msg_i = str(exc_ind.value)
    assert exc_ind.value.construct == "indirect_index"
    assert "a[idx[i]]" in msg_i
    assert "@kernel(non_polyhedral=True)" in msg_i
    # Also refuses direct `.trace()` and `.to_lir()` with zero silent downgrade!
    with pytest.raises(NonPolyhedralError):
        bad_indirect.trace()
    with pytest.raises(NonPolyhedralError):
        bad_indirect.to_lir()

    # 4. Calling a `@kernel(non_polyhedral=True)` callee from plain `@kernel`
    @kernel(non_polyhedral=True)
    def nonpoly_helper(
        n: Nat,
        x: Arr[Fin[n], Real],  # noqa: F821
        out: Arr[Fin[n], Real],  # noqa: F821
    ) -> None:
        for i in Fin[n]:
            acc = x[i]
            it = 0
            while it < 2:
                acc = acc * 0.5 + 1.0
                it += 1
            out[i] = acc

    @kernel
    def plain_calls_nonpoly(
        n: Nat,
        x: Arr[Fin[n], Real],  # noqa: F821
        out: Arr[Fin[n], Real],  # noqa: F821
    ) -> None:
        nonpoly_helper(n, x, out)

    with pytest.raises(NonPolyhedralError) as exc_call:
        Schedule(plain_calls_nonpoly)
    assert exc_call.value.construct == "non_polyhedral_callee"
    assert "nonpoly_helper" in str(exc_call.value)
    assert "@kernel(non_polyhedral=True)" in str(exc_call.value)


def test_non_polyhedral_opt_in_accepts_all_constructs_and_records_metadata() -> None:
    """``@kernel(non_polyhedral=True)`` handles while/CSR/indirect + records ledger."""

    @kernel
    def affine_helper(u: Real, v: Real) -> Real:
        return 0.5 * u + v

    @kernel(non_polyhedral=True)
    def combined_nonpoly(
        n: Nat,
        m: Nat,
        nnz: Nat,
        rowptr: Arr[Fin[n + 1], Int],  # noqa: F821
        colidx: Arr[Fin[nnz], Int],  # noqa: F821
        a: Arr[Fin[m], Real],  # noqa: F821
        out: Arr[Fin[n], Real],  # noqa: F821
    ) -> None:
        for i in Fin[n]:
            acc = 0.0
            for p in range(rowptr[i], rowptr[i + 1]):
                acc = affine_helper(acc, a[colidx[p]])
            it = 0
            while it < 2:
                acc = acc * 0.5
                it += 1
            out[i] = acc

    assert combined_nonpoly.non_polyhedral is True
    assert affine_helper.non_polyhedral is False

    # Records explicit `non_polyhedral=True` in kernel ledger facts!
    facts = combined_nonpoly.facts()
    assert len(facts) == 1
    assert facts[0].kind == "non-polyhedral"
    assert facts[0].status is Status.DECIDED
    assert facts[0].provenance["non_polyhedral"] is True

    # Native vs compiled C99 numerical parity < 1e-13.
    rng = np.random.default_rng(7)
    n, m = 8, 12
    rowptr = np.array([0, 2, 5, 5, 7, 10, 11, 14, 16], dtype=np.int64)
    nnz = int(rowptr[-1])
    colidx = rng.integers(0, m, size=nnz, dtype=np.int64)
    a = rng.standard_normal(m)

    out_ref = np.zeros(n)
    combined_nonpoly(n, m, nnz, rowptr, colidx, a, out_ref)

    fn = Schedule(combined_nonpoly).compile("c", preset="cpu_fast")
    out_c = np.zeros(n)
    fn(n, m, nnz, rowptr, colidx, a, out_c)
    np.testing.assert_allclose(out_c, out_ref, atol=1e-13, rtol=1e-13)


# ---------------------------------------------------------------------------
# 2. Multi-Layer Transforms: schedule_dynamic, double_buffer, overlap_comm, split_roles
# ---------------------------------------------------------------------------


def test_schedule_dynamic_policies_contracts_and_refusals() -> None:
    """``schedule_dynamic`` emits OpenMP guided/dynamic/worksteal and checks safety."""

    @kernel(non_polyhedral=True)
    def imbalanced_csr(
        n: Nat,
        nnz: Nat,
        rowptr: Arr[Fin[n + 1], Int],  # noqa: F821
        vals: Arr[Fin[nnz], Real],  # noqa: F821
        out: Arr[Fin[n], Real],  # noqa: F821
    ) -> None:
        for b in Fin[n]:
            acc = 0.0
            for p in range(rowptr[b], rowptr[b + 1]):
                acc = acc + vals[p] * vals[p]
            out[b] = acc

    s_guided = Schedule(imbalanced_csr).schedule_dynamic("b", policy="guided")
    c_guided = s_guided.emit_c(openmp=True)
    assert "#pragma omp parallel for schedule(guided)" in c_guided
    assert "schedule=guided" in c_guided

    s_dyn = Schedule(imbalanced_csr).schedule_dynamic("b", policy="dynamic", chunk=4)
    c_dyn = s_dyn.emit_c(openmp=True)
    assert "#pragma omp parallel for schedule(dynamic, 4)" in c_dyn

    s_ws = Schedule(imbalanced_csr).schedule_dynamic("b", policy="worksteal", chunk=2)
    c_ws = s_ws.emit_c(openmp=True)
    assert "schedule=worksteal(2)" in c_ws
    assert "#pragma omp parallel for schedule(guided, 2)" in c_ws

    # Numerical parity check on compiled C99.
    rng = np.random.default_rng(13)
    n = 10
    lengths = rng.integers(0, 9, size=n, dtype=np.int64)
    rowptr = np.zeros(n + 1, dtype=np.int64)
    rowptr[1:] = np.cumsum(lengths)
    nnz = int(rowptr[-1])
    vals = rng.standard_normal(nnz)
    out_ref = np.zeros(n)
    imbalanced_csr(n, nnz, rowptr, vals, out_ref)
    out_c = np.zeros(n)
    s_dyn.compile("c", preset="cpu_fast")(n, nnz, rowptr, vals, out_c)
    np.testing.assert_allclose(out_c, out_ref, atol=1e-13, rtol=1e-13)

    # Uncontracted indirect scatter is refused loudly unless contracted!
    @kernel(non_polyhedral=True)
    def indirect_box_scatter(
        n: Nat,
        m: Nat,
        box_dst: Arr[Fin[n], Int],  # noqa: F821
        src: Arr[Fin[n], Real],  # noqa: F821
        out: Arr[Fin[m], Real],  # noqa: F821
    ) -> None:
        it = 0
        while it < 1:
            it += 1
        for b in Fin[n]:
            out[box_dst[b]] = 2.0 * src[b]

    with pytest.raises(LIRTransformError, match="not structurally write-disjoint"):
        Schedule(indirect_box_scatter).schedule_dynamic("b", policy="guided")

    contract = DisjointWriteContract.injective("b", "box_dst", buffers=("out",))
    s_contracted = Schedule(indirect_box_scatter).schedule_dynamic(
        "b", policy="guided", chunk=8, contract=contract
    )
    assert s_contracted._lir_schedule.history[-1].evidence == "Lanky-contract"
    assert "#pragma omp parallel for schedule(guided, 8)" in s_contracted.emit_c(
        openmp=True
    )

    # Invalid policy / chunk refused loudly.
    with pytest.raises(LIRTransformError, match="invalid policy"):
        Schedule(imbalanced_csr).schedule_dynamic("b", policy="bogus")
    with pytest.raises(LIRTransformError, match="chunk must be a positive int"):
        Schedule(imbalanced_csr).schedule_dynamic("b", policy="dynamic", chunk=0)


def test_double_buffer_ring_expansion_parity_and_liveness_checks() -> None:
    """``double_buffer`` expands staged temp to ``buf[step % stages, ...]`` safely."""
    n_tiles = LIRVar("n_tiles", I64)
    tile_w = LIRConst(4, I64)
    t = LIRVar("t", I64)
    k = LIRVar("k", I64)

    knl = LIRKernel(
        name="staged_tiles",
        params=(
            LIRParam("src", F64, shape=(n_tiles, tile_w), readonly=True),
            LIRParam("out", F64, shape=(n_tiles, tile_w)),
            LIRParam("n_tiles", I64),
        ),
        body=(
            LIRFor(
                var="t",
                start=0,
                stop=n_tiles,
                step=1,
                body=(
                    LIRAlloc(
                        "stage",
                        F64,
                        shape=(tile_w,),
                        address_space=AddressSpace.PRIVATE,
                    ),
                    LIRFor(
                        var="k",
                        start=0,
                        stop=tile_w,
                        step=1,
                        body=(
                            LIRStore(
                                "stage",
                                (k,),
                                LIRBinary(
                                    "+",
                                    LIRLoad("src", (t, k), F64),
                                    LIRConst(1.0, F64),
                                    F64,
                                ),
                                address_space=AddressSpace.PRIVATE,
                            ),
                        ),
                    ),
                    LIRFor(
                        var="k",
                        start=0,
                        stop=tile_w,
                        step=1,
                        body=(
                            LIRStore(
                                "out",
                                (t, k),
                                LIRBinary(
                                    "*",
                                    LIRLoad("stage", (k,), F64, AddressSpace.PRIVATE),
                                    LIRConst(2.5, F64),
                                    F64,
                                ),
                            ),
                        ),
                    ),
                ),
            ),
        ),
    )
    assert verify_lir(knl) == []

    # 2-stage double buffer on LIRSchedule and 3-stage on Schedule facade.
    s2 = LIRSchedule(knl).double_buffer("t", "stage", stages=2)
    assert verify_lir(s2.kernel) == []
    allocs = [st for st in s2.kernel.body if isinstance(st, LIRAlloc)]
    assert len(allocs) == 1
    assert allocs[0].name == "stage"
    assert allocs[0].shape == (LIRConst(2, I64), LIRConst(4, I64))
    c_src = emit_c(s2.kernel)
    assert "loopty_mod_i64" in c_src and "2LL" in c_src

    rng = np.random.default_rng(21)
    src = rng.standard_normal((16, 4))
    out_c = np.zeros((16, 4))
    compiled = s2.compile("c")
    try:
        compiled(src=src, out=out_c, n_tiles=16)
    finally:
        compiled.close()
    np.testing.assert_allclose(out_c, 2.5 * (src + 1.0), atol=1e-13, rtol=1e-13)

    # 3-stage ring buffer via unified Schedule facade.
    s3 = Schedule(knl).double_buffer("t", "stage", stages=3)
    c3 = s3.emit_c()
    assert "loopty_mod_i64" in c3 and "3LL" in c3

    # Refusals: kernel param, stages < 2, escaping post-loop read!
    with pytest.raises(LIRTransformError, match="kernel parameter"):
        LIRSchedule(knl).double_buffer("t", "src", stages=2)
    with pytest.raises(LIRTransformError, match="stages must be an integer >= 2"):
        LIRSchedule(knl).double_buffer("t", "stage", stages=1)

    # Post-loop escape read violates liveness -> refused!
    escaping_knl = LIRKernel(
        name="escaping_buf",
        params=(
            LIRParam("src", F64, shape=(n_tiles, tile_w), readonly=True),
            LIRParam("out", F64, shape=(tile_w,)),
            LIRParam("n_tiles", I64),
        ),
        body=(
            LIRAlloc("stage", F64, shape=(tile_w,), address_space=AddressSpace.PRIVATE),
            LIRFor(
                var="t",
                start=0,
                stop=n_tiles,
                step=1,
                body=(
                    LIRStore(
                        "stage",
                        (LIRConst(0, I64),),
                        LIRLoad("src", (t, LIRConst(0, I64)), F64),
                        address_space=AddressSpace.PRIVATE,
                    ),
                    LIRStore(
                        "out",
                        (LIRConst(0, I64),),
                        LIRLoad(
                            "stage", (LIRConst(0, I64),), F64, AddressSpace.PRIVATE
                        ),
                    ),
                ),
            ),
            LIRStore(
                "out",
                (LIRConst(1, I64),),
                LIRLoad("stage", (LIRConst(0, I64),), F64, AddressSpace.PRIVATE),
            ),
        ),
    )
    with pytest.raises(LIRTransformError, match="escapes loop"):
        LIRSchedule(escaping_knl).double_buffer("t", "stage", stages=2)


def test_overlap_comm_disjointness_barrier_order_and_refusals() -> None:
    """``overlap_comm`` verifies disjointness, orders post->interior->wait->boundary."""

    @kernel(non_polyhedral=True)
    def stencil_halo(
        n: Nat,
        u: Arr[Fin[n], Real],  # noqa: F821
        ghost_left: Real,
        ghost_right: Real,
        halo_buf: Arr[Fin[2], Real],  # noqa: F821
        out: Arr[Fin[n], Real],  # noqa: F821
    ) -> None:
        it = 0
        while it < 1:
            it += 1
        with region("halo"):
            halo_buf[0] = ghost_left
            halo_buf[1] = ghost_right
        with region("boundary"):
            out[0] = 0.5 * (halo_buf[0] + u[1])
            out[n - 1] = 0.5 * (u[n - 2] + halo_buf[1])
        with region("interior"):
            for i in range(1, n - 1):
                out[i] = 0.5 * (u[i - 1] + u[i + 1])

    s0 = Schedule(stencil_halo)
    s1 = s0.overlap_comm("halo", "interior", "boundary")

    # Verify exact causal order in LIR AST:
    # halo.post -> interior -> halo.wait (LIRBarrier(GLOBAL)) -> boundary!
    top_regs = [
        st for st in s1.kernel.body if isinstance(st, LIRAffineRegion)
    ]
    assert [r.name for r in top_regs] == [
        "halo.post",
        "interior",
        "halo.wait",
        "boundary",
    ]
    assert any(
        isinstance(st, LIRBarrier) and st.scope is AddressSpace.GLOBAL
        for st in top_regs[2].body
    )

    # Lineage: old "halo" is stale; "interior" and "boundary" remain live!
    with pytest.raises(StaleRegionError) as stale_exc:
        s1.region("halo")
    assert "halo.post" in str(stale_exc.value)
    assert "halo.wait" in str(stale_exc.value)
    assert s1.region("interior").is_affine is True

    # Optimize interior region after overlap_comm + verify C99 parity < 1e-13!
    s2 = s1.on_region("interior", lambda r: r.split(r.i, 4).vectorize(r.i.inner, 4))
    rng = np.random.default_rng(31)
    n = 32
    u = rng.standard_normal(n)
    gl, gr = 1.25, -0.75
    halo_ref = np.zeros(2)
    out_ref = np.zeros(n)
    stencil_halo(n, u, gl, gr, halo_ref, out_ref)

    halo_c = np.zeros(2)
    out_c = np.zeros(n)
    s2.compile("c", preset="cpu_fast")(n, u, gl, gr, halo_c, out_c)
    np.testing.assert_allclose(out_c, out_ref, atol=1e-13, rtol=1e-13)

    # Refusal 1: overlapping interior & boundary writes to `out` -> LIRTransformError!
    @kernel(non_polyhedral=True)
    def overlapping_writes(
        n: Nat,
        u: Arr[Fin[n], Real],  # noqa: F821
        halo_buf: Arr[Fin[2], Real],  # noqa: F821
        out: Arr[Fin[n], Real],  # noqa: F821
    ) -> None:
        it = 0
        while it < 1:
            it += 1
        with region("halo"):
            halo_buf[0] = u[0]
        with region("interior"):
            for i in range(0, n):
                out[i] = u[i]
        with region("boundary"):
            out[0] = halo_buf[0]

    with pytest.raises(LIRTransformError, match="not provably write-disjoint"):
        Schedule(overlapping_writes).overlap_comm("halo", "interior", "boundary")

    # Refusal 2: interior reads halo_buf written by halo -> LIRTransformError!
    @kernel(non_polyhedral=True)
    def interior_reads_halo(
        n: Nat,
        u: Arr[Fin[n], Real],  # noqa: F821
        halo_buf: Arr[Fin[2], Real],  # noqa: F821
        out: Arr[Fin[n], Real],  # noqa: F821
    ) -> None:
        it = 0
        while it < 1:
            it += 1
        with region("halo"):
            halo_buf[0] = u[0]
        with region("interior"):
            for i in range(1, n - 1):
                out[i] = u[i] + halo_buf[0]
        with region("boundary"):
            out[0] = halo_buf[0]

    with pytest.raises(LIRTransformError, match="reads halo buffer"):
        Schedule(interior_reads_halo).overlap_comm("halo", "interior", "boundary")


def test_split_roles_barriers_lineage_and_race_refusals() -> None:
    """``split_roles`` isolates producer/consumer with shared barriers & race checks."""

    @kernel(non_polyhedral=True)
    def warp_pipe(
        n_tiles: Nat,
        a: Arr[Fin[n_tiles], Fin[4], Real],  # noqa: F821
        out: Arr[Fin[n_tiles], Fin[4], Real],  # noqa: F821
    ) -> None:
        smem: Arr[Fin[4], Real]  # noqa: F821
        it = 0
        while it < 1:
            it += 1
        for tile in Fin[n_tiles]:
            with region("tma_load"):
                for k in Fin[4]:
                    smem[k] = a[tile, k] + 1.0  # noqa: F821
            with region("wgmma_compute"):
                for k in Fin[4]:
                    out[tile, k] = 3.0 * smem[k]  # noqa: F821

    s0 = Schedule(warp_pipe)
    s1 = s0.split_roles(
        "tile",
        producer="tma_load",
        consumer="wgmma_compute",
        barrier_stages=2,
    )

    # Check explicit SHARED barriers inserted in the loop body.
    tile_loop = next(
        st for st in s1.kernel.body if isinstance(st, LIRFor) and st.var == "tile"
    )
    reg_names = [st.name for st in tile_loop.body if isinstance(st, LIRAffineRegion)]
    assert reg_names == [
        "tma_load.producer",
        "tma_load_wgmma_compute.barrier_s2",
        "wgmma_compute.consumer",
        "tma_load_wgmma_compute.release_s2",
    ]
    assert "lir.barrier(shared)" in s1.emit_c()

    # Old region names become stale in the Lineage DAG.
    with pytest.raises(StaleRegionError) as stale_p:
        s1.region("tma_load")
    assert "tma_load.producer" in str(stale_p.value)
    assert s1.region("tma_load.producer").status == AFFINE_STATUS
    assert s1.region("wgmma_compute.consumer").status == AFFINE_STATUS

    # Numerical parity < 1e-13!
    rng = np.random.default_rng(43)
    a = rng.standard_normal((12, 4))
    out_ref = np.zeros((12, 4))
    warp_pipe(12, a, out_ref)
    out_c = np.zeros((12, 4))
    s1.compile("c", preset="cpu_fast")(12, a, out_c)
    np.testing.assert_allclose(out_c, out_ref, atol=1e-13, rtol=1e-13)

    # Refusal: write-write race between producer and consumer!
    @kernel(non_polyhedral=True)
    def racing_roles(
        n: Nat,
        a: Arr[Fin[n], Real],  # noqa: F821
        out: Arr[Fin[n], Real],  # noqa: F821
    ) -> None:
        it = 0
        while it < 1:
            it += 1
        for i in Fin[n]:
            with region("prod"):
                out[i] = a[i]
            with region("cons"):
                out[i] = 2.0 * a[i]

    with pytest.raises(LIRTransformError, match="write-write race"):
        Schedule(racing_roles).split_roles("i", producer="prod", consumer="cons")


# ---------------------------------------------------------------------------
# 3. Hierarchical Nested Region Paths & Lineage DAG
# ---------------------------------------------------------------------------


def test_hierarchical_nested_region_paths_ambiguity_and_lineage() -> None:
    """Nested ``"outer/inner"`` paths resolve on both affine and LIR schedules."""

    # (A) Pure affine Schedule with nested `vcycle/up/smoother` & `vcycle/down/smoother`
    @kernel
    def nested_affine(
        n: Nat,
        x: Arr[Fin[n], Real],  # noqa: F821
        y: Arr[Fin[n], Real],  # noqa: F821
        z: Arr[Fin[n], Real],  # noqa: F821
    ) -> None:
        with region("vcycle"):
            with region("up"):
                with region("smoother"):
                    for i in Fin[n]:
                        y[i] = 0.5 * x[i] + 1.0
            with region("down"):
                with region("smoother"):
                    for i in Fin[n]:
                        z[i] = 0.25 * y[i] - 0.5

    sa = Schedule(nested_affine)
    assert not sa._is_lir_backed()
    assert sa.region("vcycle/up/smoother").outputs == ("y",)
    assert sa.region("vcycle/down/smoother").outputs == ("z",)
    assert sa.region("up/smoother").outputs == ("y",)
    assert sa.region("down/smoother").outputs == ("z",)
    # Bare ambiguous leaf name raises AmbiguousRegionError!
    with pytest.raises(AmbiguousRegionError) as amb_a:
        sa.region("smoother")
    assert len(amb_a.value.matches) == 2

    # (B) Non-polyhedral LIR Schedule with nested regions + duplicate leaf + lineage!
    @kernel(non_polyhedral=True)
    def nested_vcycle_csr(
        n_rows: Nat,
        n_cols: Nat,
        nnz: Nat,
        k: Nat,
        y: Arr[Fin[n_rows], Fin[k], Real],  # noqa: F821
        z: Arr[Fin[n_rows], Fin[k], Real],  # noqa: F821
        row_ptr: Arr[Fin[n_rows + 1], Int],  # noqa: F821
        col_idx: Arr[Fin[nnz], Int],  # noqa: F821
        vals: Arr[Fin[nnz], Real],  # noqa: F821
        b_mat: Arr[Fin[n_cols], Fin[k], Real],  # noqa: F821
    ) -> None:
        with region("vcycle"):
            with region("up"):
                with region("smoother"):
                    for row in Fin[n_rows]:
                        rs = row_ptr[row]
                        re_ = row_ptr[row + 1]
                        for p in range(rs, re_):
                            for j in Fin[k]:
                                y[row, j] += vals[p] * b_mat[col_idx[p], j]
            with region("down"):
                with region("smoother"):
                    for row in Fin[n_rows]:
                        for j in Fin[k]:
                            z[row, j] = 0.5 * y[row, j]

    sl = Schedule(nested_vcycle_csr)
    assert sl._is_lir_backed()
    r_up = sl.region("vcycle/up/smoother")
    r_down = sl.region("vcycle/down/smoother")
    assert r_up.status == NON_AFFINE_STATUS
    assert r_down.status == AFFINE_STATUS
    assert sl.region("up/smoother").hierarchical_path == "vcycle/up/smoother"
    assert sl.region("down/smoother").hierarchical_path == "vcycle/down/smoother"
    # Ambiguous bare leaf `"smoother"` raises AmbiguousRegionError!
    with pytest.raises(AmbiguousRegionError):
        sl.region("smoother")

    # Apply `on_region` directly via hierarchical nested path!
    sl_opt = sl.on_region(
        "vcycle/down/smoother",
        lambda r: r.split(r.j, 4).vectorize(r.j.inner, 4),
    )
    assert sl_opt.region("vcycle/down/smoother").status == AFFINE_STATUS

    # Apply `stage_gather` on `"vcycle/up/smoother"` -> old path becomes stale!
    sl_staged = sl_opt.stage_gather("p", "b_mat", into="b_staged")
    assert sl_staged.region("p.compute").status == AFFINE_STATUS


# ---------------------------------------------------------------------------
# 4. Smoke Prototypes for All 4 RFC Multi-Layer Killer Applications
# ---------------------------------------------------------------------------


def test_rfc_pattern1_mpi_halo_overlap_smoke() -> None:
    """RFC Pattern 1: Iterative Krylov-style while + overlapped async halo + stencil."""

    @kernel(non_polyhedral=True)
    def iterative_halo_solver(
        n: Nat,
        n_iters: Int,
        u: Arr[Fin[n], Real],  # noqa: F821
        u_next: Arr[Fin[n], Real],  # noqa: F821
        halo_recv: Arr[Fin[2], Real],  # noqa: F821
        left_bc: Real,
        right_bc: Real,
    ) -> None:
        step = 0
        while step < n_iters:
            with region("mpi_halo"):
                halo_recv[0] = left_bc
                halo_recv[1] = right_bc
            with region("boundary_stencil"):
                u_next[0] = 0.25 * halo_recv[0] + 0.5 * u[0] + 0.25 * u[1]
                u_next[n - 1] = (
                    0.25 * u[n - 2] + 0.5 * u[n - 1] + 0.25 * halo_recv[1]
                )
            with region("interior_stencil"):
                for i in range(1, n - 1):
                    u_next[i] = 0.25 * u[i - 1] + 0.5 * u[i] + 0.25 * u[i + 1]
            with region("copy_back"):
                for i in Fin[n]:
                    u[i] = u_next[i]
            step += 1

    sched = (
        Schedule(iterative_halo_solver)
        .overlap_comm("mpi_halo", "interior_stencil", "boundary_stencil")
        .on_region(
            "interior_stencil", lambda r: r.split(r.i, 4).vectorize(r.i.inner, 4)
        )
    )
    assert "lir.barrier(global)" in sched.emit_c()

    rng = np.random.default_rng(101)
    n = 24
    u_ref = rng.standard_normal(n)
    u_c = u_ref.copy()
    iterative_halo_solver(n, 3, u_ref, np.zeros(n), np.zeros(2), 0.1, -0.2)
    sched.compile("c", preset="cpu_fast")(
        n, 3, u_c, np.zeros(n), np.zeros(2), 0.1, -0.2
    )
    np.testing.assert_allclose(u_c, u_ref, atol=1e-13, rtol=1e-13)


def test_rfc_pattern2_omg_bie_vcycle_csr_smoother_smoke() -> None:
    """RFC Pattern 2: OMG-BIE V-cycle with nested CSR smoother + dynamic schedule."""

    @kernel(non_polyhedral=True)
    def omg_bie_vcycle(
        n_rows: Nat,
        n_cols: Nat,
        nnz: Nat,
        k: Nat,
        omega: Real,
        rhs: Arr[Fin[n_rows], Fin[k], Real],  # noqa: F821
        sol: Arr[Fin[n_rows], Fin[k], Real],  # noqa: F821
        row_ptr: Arr[Fin[n_rows + 1], Int],  # noqa: F821
        col_idx: Arr[Fin[nnz], Int],  # noqa: F821
        vals: Arr[Fin[nnz], Real],  # noqa: F821
        x_in: Arr[Fin[n_cols], Fin[k], Real],  # noqa: F821
    ) -> None:
        with region("vcycle"):
            for row in Fin[n_rows]:
                rs = row_ptr[row]
                re_ = row_ptr[row + 1]
                with region("smoother"):
                    for p in range(rs, re_):
                        for j in Fin[k]:
                            sol[row, j] += omega * vals[p] * x_in[col_idx[p], j]
            with region("relax"):
                for r_relax in Fin[n_rows]:
                    for j in Fin[k]:
                        sol[r_relax, j] = sol[r_relax, j] + rhs[r_relax, j]

    s0 = Schedule(omg_bie_vcycle)
    assert s0.region("vcycle/smoother").status == NON_AFFINE_STATUS
    assert s0.region("vcycle/relax").status == AFFINE_STATUS

    s1 = (
        s0.stage_gather("vcycle/smoother", "x_in", into="x_stage")
        .chunk_ragged("smoother.compute", 4)
        .schedule_dynamic("row", policy="guided", chunk=2)
        .on_region(
            "smoother.compute.main_tile",
            lambda r: r.unroll(r.dp).split(r.j, 4).vectorize(r.j.inner, 4),
        )
        .on_region("vcycle/relax", lambda r: r.split(r.j, 4).vectorize(r.j.inner, 4))
    )
    assert "#pragma omp parallel for schedule(guided, 2)" in s1.emit_c(openmp=True)

    rng = np.random.default_rng(202)
    n_rows, n_cols, k = 8, 10, 8
    lens = rng.integers(0, 7, size=n_rows, dtype=np.int64)
    row_ptr = np.zeros(n_rows + 1, dtype=np.int64)
    row_ptr[1:] = np.cumsum(lens)
    nnz = int(row_ptr[-1])
    col_idx = rng.integers(0, n_cols, size=nnz, dtype=np.int64)
    vals = rng.standard_normal(nnz)
    x_in = rng.standard_normal((n_cols, k))
    rhs = rng.standard_normal((n_rows, k))

    sol_ref = np.zeros((n_rows, k))
    omg_bie_vcycle(
        n_rows, n_cols, nnz, k, 0.7, rhs, sol_ref, row_ptr, col_idx, vals, x_in
    )
    sol_c = np.zeros((n_rows, k))
    s1.compile("c", preset="cpu_fast")(
        n_rows, n_cols, nnz, k, 0.7, rhs, sol_c, row_ptr, col_idx, vals, x_in
    )
    np.testing.assert_allclose(sol_c, sol_ref, atol=1e-13, rtol=1e-13)


def test_rfc_pattern3_per_panel_newton_while_and_quadrature_smoke() -> None:
    """RFC Pattern 3: Dynamic parallel panels -> Newton while -> affine helper."""

    @kernel
    def gl_quad_step(x: Real, target: Real) -> Real:
        # Plain strictly polyhedral scalar helper: one Newton update for x^2 = target.
        return 0.5 * (x + target / x)

    @kernel(non_polyhedral=True)
    def per_panel_newton_quad(
        n_panels: Nat,
        targets: Arr[Fin[n_panels], Real],  # noqa: F821
        out: Arr[Fin[n_panels], Real],  # noqa: F821
        tol: Real,
        max_it: Int,
    ) -> None:
        for p in Fin[n_panels]:
            t = targets[p]
            x = 1.0 + 0.5 * t
            it = 0
            while it < max_it and abs(x * x - t) > tol:
                x = gl_quad_step(x, t)
                it += 1
            out[p] = x

    assert gl_quad_step.non_polyhedral is False
    assert per_panel_newton_quad.non_polyhedral is True

    sched = Schedule(per_panel_newton_quad).schedule_dynamic(
        "p", policy="worksteal", chunk=4
    )
    assert "schedule=worksteal(4)" in sched.emit_c(openmp=True)

    targets = np.linspace(0.5, 25.0, 20)
    out_ref = np.zeros_like(targets)
    per_panel_newton_quad(len(targets), targets, out_ref, 1e-12, 30)

    out_c = np.zeros_like(targets)
    sched.compile("c", preset="cpu_fast")(len(targets), targets, out_c, 1e-12, 30)
    np.testing.assert_allclose(out_c, np.sqrt(targets), atol=1e-11, rtol=1e-11)
    np.testing.assert_allclose(out_c, out_ref, atol=1e-13, rtol=1e-13)


def test_rfc_pattern4_warp_role_producer_consumer_double_buffer_smoke() -> None:
    """RFC Pattern 4: Persistent double-buffered producer/consumer role split."""
    n_tiles = LIRVar("n_tiles", I64)
    tile_w = LIRConst(4, I64)
    tile = LIRVar("tile", I64)
    k = LIRVar("k", I64)

    knl = LIRKernel(
        name="hopper_persistent_gemm_smoke",
        params=(
            LIRParam("a_tiles", F64, shape=(n_tiles, tile_w), readonly=True),
            LIRParam("scale", F64, shape=(tile_w,), readonly=True),
            LIRParam("out_tiles", F64, shape=(n_tiles, tile_w)),
            LIRParam("n_tiles", I64),
        ),
        body=(
            LIRFor(
                var="tile",
                start=0,
                stop=n_tiles,
                step=1,
                body=(
                    LIRAlloc(
                        "smem_a",
                        F64,
                        shape=(tile_w,),
                        address_space=AddressSpace.PRIVATE,
                    ),
                    LIRAffineRegion(
                        name="tma_producer",
                        body=(
                            LIRFor(
                                var="k",
                                start=0,
                                stop=tile_w,
                                step=1,
                                body=(
                                    LIRStore(
                                        "smem_a",
                                        (k,),
                                        LIRLoad("a_tiles", (tile, k), F64),
                                        address_space=AddressSpace.PRIVATE,
                                    ),
                                ),
                            ),
                        ),
                    ),
                    LIRAffineRegion(
                        name="wgmma_consumer",
                        body=(
                            LIRFor(
                                var="k",
                                start=0,
                                stop=tile_w,
                                step=1,
                                body=(
                                    LIRStore(
                                        "out_tiles",
                                        (tile, k),
                                        LIRBinary(
                                            "*",
                                            LIRLoad(
                                                "smem_a",
                                                (k,),
                                                F64,
                                                AddressSpace.PRIVATE,
                                            ),
                                            LIRLoad("scale", (k,), F64),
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
    )

    s_final = (
        Schedule(knl)
        .double_buffer("tile", "smem_a", stages=2)
        .split_roles(
            "tile",
            producer="tma_producer",
            consumer="wgmma_consumer",
            barrier_stages=2,
        )
    )
    c_src = s_final.emit_c()
    assert "loopty_mod_i64" in c_src and "2LL" in c_src
    assert "lir.barrier(shared)" in c_src

    rng = np.random.default_rng(404)
    a_tiles = rng.standard_normal((16, 4))
    scale = rng.standard_normal(4)
    out_c = np.zeros((16, 4))
    compiled = s_final.compile("c")
    compiled(a_tiles=a_tiles, scale=scale, out_tiles=out_c, n_tiles=16)
    np.testing.assert_allclose(out_c, a_tiles * scale[None, :], atol=1e-13, rtol=1e-13)
