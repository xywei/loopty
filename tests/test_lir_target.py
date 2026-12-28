# SPDX-License-Identifier: MIT
"""End-to-end tests for ``LIRTarget(lp.TargetBase)`` + ``LIRASTBuilder``.

Covers:
1. Target protocol, pickling, and ``LoopyKeyBuilder`` cache compatibility.
2. Polyhedral soundness stress tests (``substitute``, ``fuse(shift=1/2)``,
   ``split``, ``tile``, ``interchange``, ``skew``, ``expand_reduction``,
   ``contract``/windowing, barriers, select/cast/floordiv) verified numerically
   against NumPy via compiled C99.
3. Custom ``pytools.tag.Tag`` preservation (``LooptySimdTag``, ``LooptyOmpTag``,
   ``LooptyUnrollTag``, ``LooptyPrefetchTag``, ``LooptyNoAliasTag``,
   ``LooptyIntrinsicTag``) and mangled hardware intrinsics (``fma``, ``rsqrt``,
   custom ``static inline`` helpers, AVX-512/CUDA/WASM hooks).
4. Bidirectional arbitrary-depth ``loopy <-> LIR`` composition:
   - ``LIR -> loopy`` 3-stage DAG in ONE ``loopty.aot`` ``.so`` + launch latency
   - ``LIR -> loopy`` via ``lower_affine_regions_via_loopy``
   - ``loopy -> LIR`` parallel outer loop over CSR ragged inner ``LIRKernel``
   - ``loopy -> LIR -> loopy`` 3-level sandwich (parallel panels -> ``while``
     Newton -> Gauss-Legendre quadrature) compiled into ONE ``.so`` verified
     to ``< 1e-13``.
"""

from __future__ import annotations

import pickle
import time
from pathlib import Path

import loopy as lp
import numpy as np
import pytest

from loopty import Arr, Fin, Nat, Real, Schedule, kernel
from loopty import sum as lsum
from loopty.backends.lir_target import (
    BUILTIN_INTRINSICS,
    IntrinsicSpec,
    LIRASTBuilder,
    LIRLoweredUnit,
    LIRTarget,
    LooptyIntrinsicTag,
    LooptyNoAliasTag,
    LooptyOmpTag,
    LooptyPrefetchTag,
    LooptySimdTag,
    LooptyUnrollTag,
    compose_lir_dag,
    lower_affine_regions_via_loopy,
    lower_loopy_to_lir,
    lower_loopy_to_lir_unit,
    make_mangle_info,
    register_lir_callee,
    register_loopty_intrinsics,
)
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
    verify_lir,
)


def _compile_unit(
    unit: LIRLoweredUnit, tmp_path: Path, name: str, *, openmp: bool = False
):
    """Build and load a single-binary AOT shared library for ``unit``."""
    art = unit.build_library(
        tmp_path / name,
        name=name,
        openmp=openmp,
        opt_level=2,
        march_native=False,
        verify_readback=False,
    )
    return art, art.load()


def _has_stmt(stmts, cls) -> bool:
    for st in stmts:
        if isinstance(st, cls):
            return True
        if isinstance(st, LIRFor) and _has_stmt(st.body, cls):
            return True
        if isinstance(st, LIRIf) and (
            _has_stmt(st.then_body, cls) or _has_stmt(st.else_body, cls)
        ):
            return True
        if isinstance(st, LIRWhile) and _has_stmt(st.body, cls):
            return True
    return False


# ---------------------------------------------------------------------------
# 1. Target Protocol, Pickling, and Cache-Key Compatibility
# ---------------------------------------------------------------------------


def test_lir_target_protocol_and_pickling() -> None:
    tgt = LIRTarget()
    assert isinstance(tgt, lp.TargetBase)
    assert isinstance(tgt, lp.CFamilyTarget)
    assert isinstance(tgt.get_device_ast_builder(), LIRASTBuilder)

    roundtrip = pickle.loads(pickle.dumps(tgt))
    assert roundtrip == tgt
    assert hash(roundtrip) == hash(tgt)

    from loopy.tools import LoopyKeyBuilder

    kb = LoopyKeyBuilder()
    h1 = kb(tgt)
    h2 = kb(roundtrip)
    assert h1 == h2


# ---------------------------------------------------------------------------
# 2. Polyhedral Soundness Stress Tests (Compiled & Verified vs NumPy)
# ---------------------------------------------------------------------------


def test_soundness_substitute_exact_and_no_temp(tmp_path: Path) -> None:
    """``substitute`` eliminates temporary storage and computes exact ``2*x + 1``."""

    @kernel
    def two_stage_sub(n: Nat, x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]):
        tmp = Arr.zeros_like(x)
        for i in Fin[n]:
            tmp[i] = 2.0 * x[i]
        for i in Fin[n]:
            out[i] = tmp[i] + 1.0

    sched = Schedule(two_stage_sub, target="c").substitute(two_stage_sub.tmp)
    unit = lower_loopy_to_lir_unit(sched)
    assert verify_lir(unit.kernel) == []
    # Temporary buffer must be eliminated by loopy substitution expansion.
    assert not _has_stmt(unit.kernel.body, LIRAlloc)

    _art, lib = _compile_unit(unit, tmp_path, "sub_exact")
    for n in (1, 7, 16, 65):
        x = np.linspace(-3.5, 4.25, n, dtype=np.float64)
        out = np.full(n, -999.0, dtype=np.float64)
        lib.two_stage_sub(n, x, out)
        np.testing.assert_allclose(out, 2.0 * x + 1.0, rtol=1e-14, atol=1e-14)


@pytest.mark.parametrize("shift", [1, 2])
def test_soundness_fuse_shift_isl_guards_and_zero_oob(
    tmp_path: Path, shift: int
) -> None:
    """``fuse(..., shift=1/2)`` emits ISL ``if`` guards with exact bounds & 0 OOB."""

    @kernel
    def shifted_pipe(n: Nat, x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]):
        tmp = Arr.zeros_like(x)
        for i in Fin[n]:
            tmp[i] = 2.0 * x[i]
        for i in Fin[n]:
            out[i] = tmp[i] + 1.0

    s0 = Schedule(shifted_pipe, target="c")
    sched = s0.fuse(s0.loop(s0.order[0]), s0.loop(s0.order[1]), shift=shift)
    unit = lower_loopy_to_lir_unit(sched)
    assert verify_lir(unit.kernel) == []
    # ISL domain guards must be present as structured LIRIf nodes.
    assert _has_stmt(unit.kernel.body, LIRIf)
    c_src = unit.emit_c()
    assert "if (" in c_src

    _art, lib = _compile_unit(unit, tmp_path, f"fuse_shift_{shift}")
    for n in (1, 2, 3, 5, 17, 64):
        x = np.linspace(1.0, float(n), n, dtype=np.float64)
        # Surround out with sentinel guard values to prove zero OOB writes!
        padded = np.full(n + 8, -7777.0, dtype=np.float64)
        out_view = padded[4 : 4 + n]
        lib.shifted_pipe(n, x, out_view)
        np.testing.assert_allclose(out_view, 2.0 * x + 1.0, rtol=1e-14, atol=1e-14)
        np.testing.assert_array_equal(padded[:4], -7777.0)
        np.testing.assert_array_equal(padded[4 + n :], -7777.0)


def test_soundness_split_tile_interchange_skew_reduction_window(
    tmp_path: Path,
) -> None:
    """Core polyhedral transforms lower via ``loopy -> LIRTarget`` with NumPy parity."""

    # 1. split (non-divisible length)
    @kernel
    def k_split(
        n: Nat, x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]  # noqa: F821
    ):
        for i in Fin[n]:
            out[i] = 3.0 * x[i] - 2.0

    u_split = lower_loopy_to_lir_unit(Schedule(k_split, target="c").split(k_split.i, 4))
    assert verify_lir(u_split.kernel) == []
    _, lib_split = _compile_unit(u_split, tmp_path, "test_split")
    x1 = np.arange(19, dtype=np.float64)
    o1 = np.zeros_like(x1)
    lib_split.k_split(19, x1, o1)
    np.testing.assert_allclose(o1, 3.0 * x1 - 2.0, rtol=1e-14)

    # 2. tile + interchange on 2D array (non-divisible dims)
    @kernel
    def k_tile(
        m: Nat,
        n: Nat,
        a: Arr[Fin[m], Fin[n], Real],  # noqa: F821
        out: Arr[Fin[m], Fin[n], Real],  # noqa: F821
    ):
        for i in Fin[m]:
            for j in Fin[n]:
                out[i, j] = a[i, j] * 1.5 + 0.25

    s_tile = Schedule(k_tile, target="c").tile(k_tile.i, k_tile.j, 4, 4)
    s_tile = s_tile.interchange(
        s_tile.loop(s_tile.order[1]), s_tile.loop(s_tile.order[0])
    )
    u_tile = lower_loopy_to_lir_unit(s_tile)
    assert verify_lir(u_tile.kernel) == []
    _, lib_tile = _compile_unit(u_tile, tmp_path, "test_tile")
    a2 = np.arange(13 * 11, dtype=np.float64).reshape(13, 11)
    o2 = np.zeros_like(a2)
    lib_tile.k_tile(13, 11, a2, o2)
    np.testing.assert_allclose(o2, a2 * 1.5 + 0.25, rtol=1e-14)

    # 3. skew
    @kernel
    def k_skew(
        m: Nat,
        n: Nat,
        a: Arr[Fin[m], Fin[n], Real],  # noqa: F821
        out: Arr[Fin[m], Fin[n], Real],  # noqa: F821
    ):
        for i in Fin[m]:
            for j in Fin[n]:
                out[i, j] = a[i, j] + 5.0

    s_skew = Schedule(k_skew, target="c").skew(k_skew.i, k_skew.j, 1)
    u_skew = lower_loopy_to_lir_unit(s_skew)
    assert verify_lir(u_skew.kernel) == []
    _, lib_skew = _compile_unit(u_skew, tmp_path, "test_skew")
    o3 = np.zeros_like(a2)
    lib_skew.k_skew(13, 11, a2, o3)
    np.testing.assert_allclose(o3, a2 + 5.0, rtol=1e-14)

    # 4. expand_reduction (matvec)
    @kernel
    def k_matvec(
        m: Nat,
        n: Nat,
        a: Arr[Fin[m], Fin[n], Real],  # noqa: F821
        x: Arr[Fin[n], Real],  # noqa: F821
        out: Arr[Fin[m], Real],  # noqa: F821
    ):
        for i in Fin[m]:
            out[i] = lsum(a[i, j] * x[j] for j in Fin[n])

    s_red = Schedule(k_matvec, target="c").expand_reduction(k_matvec.j)
    u_red = lower_loopy_to_lir_unit(s_red)
    assert verify_lir(u_red.kernel) == []
    _, lib_red = _compile_unit(u_red, tmp_path, "test_expand_red")
    xv = np.linspace(0.5, 2.5, 11, dtype=np.float64)
    ov = np.zeros(13, dtype=np.float64)
    lib_red.k_matvec(13, 11, a2, xv, ov)
    np.testing.assert_allclose(ov, a2 @ xv, rtol=1e-13, atol=1e-13)

    # 5. window / contract (fused producer-consumer contracted to window[1])
    @kernel
    def k_win(
        n: Nat, x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]  # noqa: F821
    ):
        tmp = Arr.zeros_like(x)
        for i in Fin[n]:
            tmp[i] = 2.0 * x[i] + 3.0
        for i in Fin[n]:
            out[i] = tmp[i] * tmp[i]

    s_w0 = Schedule(k_win, target="c")
    s_w = s_w0.fuse(s_w0.loop(s_w0.order[0]), s_w0.loop(s_w0.order[1])).contract(
        k_win.tmp
    )
    u_win = lower_loopy_to_lir_unit(s_w)
    assert verify_lir(u_win.kernel) == []
    _, lib_win = _compile_unit(u_win, tmp_path, "test_window")
    ow = np.zeros_like(x1)
    lib_win.k_win(19, x1, ow)
    np.testing.assert_allclose(ow, (2.0 * x1 + 3.0) ** 2, rtol=1e-13)


def test_select_cast_floordiv_and_barrier_lowering(tmp_path: Path) -> None:
    """Ternary ``If``, ``TypeCast``, integer ``//``/``%``, and ``Barrier`` lower."""
    import pymbolic.primitives as pp
    from loopy.symbolic import TypeCast

    tu = lp.make_kernel(
        "{[i]: 0 <= i < n}",
        [
            lp.Assignment(
                pp.Subscript(pp.Variable("out"), pp.Variable("i")),
                pp.If(
                    pp.Comparison(
                        pp.Subscript(pp.Variable("x"), pp.Variable("i")), ">", 0.0
                    ),
                    pp.Subscript(pp.Variable("x"), pp.Variable("i")),
                    -pp.Subscript(pp.Variable("x"), pp.Variable("i")),
                )
                + TypeCast(
                    np.float64,
                    pp.FloorDiv(pp.Variable("i"), 3)
                    + pp.Remainder(pp.Variable("i"), 3),
                ),
                id="s0",
            )
        ],
        [
            lp.ValueArg("n", np.int64),
            lp.GlobalArg("x", np.float64, ("n",)),
            lp.GlobalArg("out", np.float64, ("n",)),
        ],
        name="sel_div_mod",
        lang_version=(2018, 2),
    )
    unit = lower_loopy_to_lir_unit(tu)
    assert verify_lir(unit.kernel) == []
    _, lib = _compile_unit(unit, tmp_path, "sel_div_mod")
    n = 15
    x = np.linspace(-5.0, 5.0, n, dtype=np.float64)
    out = np.zeros(n, dtype=np.float64)
    lib.sel_div_mod(n, x, out)
    idx = np.arange(n, dtype=np.int64)
    expected = np.abs(x) + (idx // 3 + idx % 3).astype(np.float64)
    np.testing.assert_allclose(out, expected, rtol=1e-14)

    # Barrier lowering check (between two sequential phases over LOCAL memory)
    b_tu = lp.make_kernel(
        "{[i0, i1]: 0 <= i0 < 8 and 0 <= i1 < 8}",
        """
        tmp[i0] = x[i0] * 2.0 {id=w}
        ... lbarrier {dep=w, id=bar}
        out[i1] = tmp[i1] + 1.0 {dep=bar}
        """,
        [
            lp.GlobalArg("x", np.float64, (8,)),
            lp.GlobalArg("out", np.float64, (8,)),
            lp.TemporaryVariable(
                "tmp", np.float64, (8,), address_space=lp.AddressSpace.LOCAL
            ),
        ],
        name="with_barrier",
        lang_version=(2018, 2),
    )
    b_knl = lower_loopy_to_lir(b_tu)
    assert verify_lir(b_knl) == []
    assert _has_stmt(b_knl.body, LIRBarrier)


# ---------------------------------------------------------------------------
# 3. Custom Tag Preservation & Mangled Intrinsics
# ---------------------------------------------------------------------------


def test_custom_tags_survive_tiling_and_emit_pragmas() -> None:
    """``LooptyOmpTag``, ``LooptySimdTag``, ``LooptyUnrollTag`` emit C pragmas."""
    tu = lp.make_kernel(
        "{[i, j]: 0 <= i < m and 0 <= j < n}",
        "out[i, j] = a[i, j] + b[i, j] {id=s0}",
        [
            lp.ValueArg("m", np.int64),
            lp.ValueArg("n", np.int64),
            lp.GlobalArg(
                "a", np.float64, ("m", "n"), tags=frozenset({LooptyNoAliasTag()})
            ),
            lp.GlobalArg(
                "b", np.float64, ("m", "n"), tags=frozenset({LooptyNoAliasTag()})
            ),
            lp.GlobalArg("out", np.float64, ("m", "n")),
        ],
        name="tagged_add",
        lang_version=(2018, 2),
    )
    tu = lp.split_iname(
        tu,
        "i",
        4,
        outer_tag=LooptyOmpTag("static"),
        inner_tag=LooptyUnrollTag(4),
    )
    tu = lp.split_iname(
        tu,
        "j",
        8,
        outer_tag=LooptyPrefetchTag(locality=3),
        inner_tag=LooptySimdTag(8),
    )
    tu = lp.prioritize_loops(tu, "i_outer,i_inner,j_outer,j_inner")

    unit = lower_loopy_to_lir_unit(tu)
    assert verify_lir(unit.kernel) == []

    # Verify structured metadata on LIRFor nodes directly.
    loops: dict[str, LIRFor] = {}

    def collect_loops(stmts):
        for st in stmts:
            if isinstance(st, LIRFor):
                loops[st.var] = st
                collect_loops(st.body)
            elif isinstance(st, LIRIf):
                collect_loops(st.then_body)

    collect_loops(unit.kernel.body)
    assert loops["i_outer"].parallel is True
    assert loops["i_inner"].unroll == 4
    assert loops["j_inner"].vector_lanes == 8

    # Verify metadata preservation for prefetch and no-alias tags.
    assert set(unit.metadata["no_alias_args"]) == {"a", "b"}
    assert unit.metadata["inames"]["j_outer"]["prefetch"]["locality"] == 3

    # Verify emitted C99 pragmas!
    c_src = unit.emit_c(openmp=True, simd=True, unroll_pragmas=True)
    assert "#pragma omp parallel for schedule(static)" in c_src
    assert "#pragma omp simd" in c_src
    assert "#pragma GCC unroll 4" in c_src
    assert "#pragma clang loop unroll_count(4)" in c_src


def test_mangled_intrinsics_fma_rsqrt_and_custom_helper(tmp_path: Path) -> None:
    """Built-in ``fma``/``rsqrt`` and custom ``static inline`` intrinsics execute."""
    custom_horner = IntrinsicSpec(
        name="horner2",
        target_name="loopty_custom_horner2",
        n_args=3,
        arg_dtypes=("f64", "f64", "f64"),
        result_dtype="f64",
        preamble="""\
static inline double loopty_custom_horner2(double x, double a, double b) {
    return fma(fma(a, x, b), x, 1.0);
}""",
        preamble_key="45_custom_horner2",
        isa_family="custom",
    )

    tu = lp.make_kernel(
        "{[i]: 0 <= i < n}",
        """
        for i
            out[i] = fma(rsqrt(x[i]), y[i], horner2(z[i], 2.0, -3.0)) {id=s0}
        end
        """,
        [
            lp.ValueArg("n", np.int64),
            lp.GlobalArg("x", np.float64, ("n",)),
            lp.GlobalArg("y", np.float64, ("n",)),
            lp.GlobalArg("z", np.float64, ("n",)),
            lp.GlobalArg("out", np.float64, ("n",)),
        ],
        name="intrinsic_kernel",
        lang_version=(2018, 2),
    )
    tu = lp.tag_instructions(
        tu,
        LooptyIntrinsicTag(name="horner2", target_name="loopty_custom_horner2"),
        within="id:s0",
    )
    tu = register_loopty_intrinsics(tu, [custom_horner], include_builtins=True)

    unit = lower_loopy_to_lir_unit(tu, intrinsics=[custom_horner])
    assert verify_lir(unit.kernel) == []

    c_src = unit.emit_c()
    assert "fma(" in c_src
    assert "loopty_rsqrt_f64(" in c_src
    assert "loopty_custom_horner2(" in c_src
    assert "static inline double loopty_custom_horner2" in c_src

    _, lib = _compile_unit(unit, tmp_path, "intrinsic_test")
    n = 32
    x = np.linspace(1.0, 9.0, n, dtype=np.float64)
    y = np.linspace(-2.0, 4.0, n, dtype=np.float64)
    z = np.linspace(-1.5, 1.5, n, dtype=np.float64)
    out = np.zeros(n, dtype=np.float64)
    lib.intrinsic_kernel(n, x, y, z, out)

    expected = (1.0 / np.sqrt(x)) * y + (2.0 * z * z - 3.0 * z + 1.0)
    np.testing.assert_allclose(out, expected, rtol=1e-14, atol=1e-14)


def test_builtin_isa_gpu_wasm_intrinsic_hooks() -> None:
    """Verify AVX-512 BF16/VNNI, CUDA Tensor Core, and WASM SIMD128 hook specs."""
    expected_hooks = {
        "fma",
        "rsqrt",
        "avx512_dpbf16_ps",
        "avx512_dpbusd_epi32",
        "cuda_mma_sync",
        "cuda_dmma_sync",
        "cuda_wgmma_mma_async",
        "cuda_mbarrier_arrive",
        "wasm_f64x2_fma",
    }
    assert expected_hooks.issubset(BUILTIN_INTRINSICS.keys())

    # Check CallMangleInfo resolution on f32 and f64
    mi_fma_f32 = BUILTIN_INTRINSICS["fma"].resolve_mangle_info(
        (np.float32, np.float32, np.float32)
    )
    assert mi_fma_f32.target_name == "fmaf"
    mi_cuda = make_mangle_info("loopty_cuda_dmma_sync", (F64,), (F64, F64, F64))
    assert mi_cuda.target_name == "loopty_cuda_dmma_sync"

    # Lower a kernel invoking wasm_f64x2_fma & cuda_dmma_sync hooks through LIRTarget
    tu = lp.make_kernel(
        "{[i]: 0 <= i < n}",
        "out[i] = wasm_f64x2_fma(a[i], b[i], c[i])",
        [
            lp.ValueArg("n", np.int64),
            lp.GlobalArg("a", np.float64, ("n",)),
            lp.GlobalArg("b", np.float64, ("n",)),
            lp.GlobalArg("c", np.float64, ("n",)),
            lp.GlobalArg("out", np.float64, ("n",)),
        ],
        name="wasm_hook_k",
        lang_version=(2018, 2),
    )
    unit = lower_loopy_to_lir_unit(tu)
    assert verify_lir(unit.kernel) == []
    c_src = unit.emit_c()
    assert "loopty_wasm_f64x2_fma(" in c_src
    assert "wasm_simd128" in c_src


# ---------------------------------------------------------------------------
# 4. Bidirectional Arbitrary-Depth Composition & Single-Binary AOT Benchmark
# ---------------------------------------------------------------------------


def test_lir_to_loopy_three_stage_dag_single_binary_and_latency(
    tmp_path: Path,
) -> None:
    """``LIR -> loopy``: 3-stage DAG chained in LIR compiled into ONE ``.so``."""

    @kernel
    def stage1_scale(n: Nat, x: Arr[Fin[n], Real], alpha: Real, out: Arr[Fin[n], Real]):
        for i in Fin[n]:
            out[i] = alpha * x[i] + 1.0

    @kernel
    def stage2_poly(n: Nat, x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]):
        tmp = Arr.zeros_like(x)
        for i in Fin[n]:
            tmp[i] = x[i] * x[i]
        for i in Fin[n]:
            out[i] = tmp[i] - 0.5 * x[i]

    @kernel
    def stage3_axpy(
        n: Nat,
        a: Arr[Fin[n], Real],
        b: Arr[Fin[n], Real],
        out: Arr[Fin[n], Real],
    ):
        for i in Fin[n]:
            out[i] = a[i] + 2.0 * b[i]

    s1 = Schedule(stage1_scale, target="c").split(stage1_scale.i, 4)
    s1 = s1.vectorize(s1.loop("i_inner"))
    s2 = Schedule(stage2_poly, target="c").substitute(stage2_poly.tmp)
    s3 = Schedule(stage3_axpy, target="c").split(stage3_axpy.i, 4)

    # Outer LIR driver chains all 3 polyhedral callees using workspace buffers.
    driver = LIRKernel(
        name="three_stage_dag",
        params=(
            LIRParam("n", I64),
            LIRParam("x", F64, (LIRVar("n", I64),), AddressSpace.GLOBAL, readonly=True),
            LIRParam("y", F64, (LIRVar("n", I64),), AddressSpace.GLOBAL, readonly=True),
            LIRParam("alpha", F64),
            LIRParam("buf1", F64, (LIRVar("n", I64),), AddressSpace.GLOBAL),
            LIRParam("buf2", F64, (LIRVar("n", I64),), AddressSpace.GLOBAL),
            LIRParam("out", F64, (LIRVar("n", I64),), AddressSpace.GLOBAL),
        ),
        body=(
            LIRKernelCall(
                "stage1_scale", (LIRVar("n", I64), "x", LIRVar("alpha", F64), "buf1")
            ),
            LIRKernelCall("stage2_poly", (LIRVar("n", I64), "buf1", "buf2")),
            LIRKernelCall("stage3_axpy", (LIRVar("n", I64), "buf2", "y", "out")),
        ),
    )

    unit = compose_lir_dag(
        driver,
        polyhedral_callees={
            "stage1_scale": s1,
            "stage2_poly": s2,
            "stage3_axpy": s3,
        },
    )
    assert unit.verify() == []
    assert [c.name for c in unit.callees] == [
        "stage1_scale",
        "stage2_poly",
        "stage3_axpy",
    ]

    art, lib = _compile_unit(unit, tmp_path, "three_stage_dag_so", openmp=False)
    assert art.shared_lib_path is not None and art.shared_lib_path.is_file()

    n = 1024
    x = np.linspace(-2.0, 2.0, n, dtype=np.float64)
    y = np.linspace(0.1, 3.1, n, dtype=np.float64)
    alpha = 1.75
    buf1 = np.zeros(n, dtype=np.float64)
    buf2 = np.zeros(n, dtype=np.float64)
    out = np.zeros(n, dtype=np.float64)

    lib.three_stage_dag(n, x, y, alpha, buf1, buf2, out)
    t1 = alpha * x + 1.0
    t2 = t1 * t1 - 0.5 * t1
    expected = t2 + 2.0 * y
    np.testing.assert_allclose(out, expected, rtol=1e-13, atol=1e-13)

    # Single-call AOT launch latency benchmark (zero Python dispatch between stages!).
    for _ in range(20):
        lib.three_stage_dag(n, x, y, alpha, buf1, buf2, out)
    samples_us: list[float] = []
    for _ in range(200):
        t0 = time.perf_counter_ns()
        lib.three_stage_dag(n, x, y, alpha, buf1, buf2, out)
        samples_us.append((time.perf_counter_ns() - t0) / 1_000.0)
    median_us = float(np.median(samples_us))
    print(f"\n[AOT 3-stage DAG single-call latency] n={n}: median={median_us:.2f} us")
    assert median_us < 10_000.0  # Generous CI guard; typically ~1-5 us.


def test_lir_affine_region_lowered_via_loopy(tmp_path: Path) -> None:
    """``LIR -> loopy`` via ``lower_affine_regions_via_loopy`` inside ``while``."""
    outer = LIRKernel(
        name="iter_relax",
        params=(
            LIRParam("n", I64),
            LIRParam(
                "rhs", F64, (LIRVar("n", I64),), AddressSpace.GLOBAL, readonly=True
            ),
            LIRParam("u", F64, (LIRVar("n", I64),), AddressSpace.GLOBAL),
            LIRParam("n_steps", I64),
        ),
        body=(
            LIRAlloc("step", I64, (), AddressSpace.PRIVATE, init=LIRConst(0, I64)),
            LIRWhile(
                cond=LIRBinary("<", LIRVar("step", I64), LIRVar("n_steps", I64), BOOL),
                name="relax_loop",
                body=(
                    LIRAffineRegion(
                        name="jacobi_sweep",
                        inputs=("rhs", "u"),
                        outputs=("u",),
                        params=("n",),
                        body=(
                            LIRFor(
                                var="i",
                                start=0,
                                stop=LIRVar("n", I64),
                                body=(
                                    LIRStore(
                                        "u",
                                        (LIRVar("i", I64),),
                                        LIRBinary(
                                            "+",
                                            LIRBinary(
                                                "*",
                                                LIRConst(0.5, F64),
                                                LIRLoad("u", (LIRVar("i", I64),), F64),
                                                F64,
                                            ),
                                            LIRBinary(
                                                "*",
                                                LIRConst(0.5, F64),
                                                LIRLoad(
                                                    "rhs", (LIRVar("i", I64),), F64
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
                    LIRStore(
                        "step",
                        (),
                        LIRBinary("+", LIRVar("step", I64), LIRConst(1, I64), I64),
                        AddressSpace.PRIVATE,
                    ),
                ),
            ),
        ),
    )

    unit = lower_affine_regions_via_loopy(
        outer,
        region_transforms={
            "jacobi_sweep": lambda tu: lp.split_iname(
                tu, "i", 4, inner_tag=LooptySimdTag(4)
            )
        },
    )
    assert unit.verify() == []
    assert len(unit.callees) == 1

    _, lib = _compile_unit(unit, tmp_path, "iter_relax_so")
    n = 35
    rhs = np.linspace(1.0, 10.0, n, dtype=np.float64)
    u = np.zeros(n, dtype=np.float64)
    lib.iter_relax(n, rhs, u, 10)
    expected = rhs * (1.0 - 0.5**10)
    np.testing.assert_allclose(u, expected, rtol=1e-14, atol=1e-14)


def test_loopy_to_lir_csr_gather_helper(tmp_path: Path) -> None:
    """``loopy -> LIR``: outer ``loopy`` parallel loop invokes inner CSR kernel."""
    csr_row_dot = LIRKernel(
        name="csr_row_dot",
        params=(
            LIRParam("row", I64),
            LIRParam(
                "rowptr", I64, (LIRConst(1, I64),), AddressSpace.GLOBAL, readonly=True
            ),
            LIRParam(
                "colidx", I64, (LIRConst(1, I64),), AddressSpace.GLOBAL, readonly=True
            ),
            LIRParam(
                "vals", F64, (LIRConst(1, I64),), AddressSpace.GLOBAL, readonly=True
            ),
            LIRParam("x", F64, (LIRConst(1, I64),), AddressSpace.GLOBAL, readonly=True),
        ),
        body=(
            LIRLet("start", LIRLoad("rowptr", (LIRVar("row", I64),), I64), I64),
            LIRLet(
                "stop",
                LIRLoad(
                    "rowptr",
                    (LIRBinary("+", LIRVar("row", I64), LIRConst(1, I64), I64),),
                    I64,
                ),
                I64,
            ),
            LIRAlloc("acc", F64, (), AddressSpace.PRIVATE, init=LIRConst(0.0, F64)),
            LIRFor(
                var="k",
                start=LIRVar("start", I64),
                stop=LIRVar("stop", I64),
                body=(
                    LIRLet("col", LIRLoad("colidx", (LIRVar("k", I64),), I64), I64),
                    LIRStore(
                        "acc",
                        (),
                        LIRBinary(
                            "+",
                            LIRVar("acc", F64),
                            LIRBinary(
                                "*",
                                LIRLoad("vals", (LIRVar("k", I64),), F64),
                                LIRLoad("x", (LIRVar("col", I64),), F64),
                                F64,
                            ),
                            F64,
                        ),
                        AddressSpace.PRIVATE,
                    ),
                ),
            ),
            LIRLet("__return__", LIRVar("acc", F64), F64),
        ),
        return_type=F64,
    )
    assert verify_lir(csr_row_dot) == []

    outer_tu = lp.make_kernel(
        "{[b]: 0 <= b < n_rows}",
        """
        for b
            y[b] = csr_row_dot(b, rowptr[:], colidx[:], vals[:], x[:])
        end
        """,
        [
            lp.ValueArg("n_rows", np.int64),
            lp.ValueArg("nnz", np.int64),
            lp.ValueArg("n_cols", np.int64),
            lp.GlobalArg("rowptr", np.int64, ("n_rows + 1",)),
            lp.GlobalArg("colidx", np.int64, ("nnz",)),
            lp.GlobalArg("vals", np.float64, ("nnz",)),
            lp.GlobalArg("x", np.float64, ("n_cols",)),
            lp.GlobalArg("y", np.float64, ("n_rows",)),
        ],
        name="spmv_loopy_over_lir",
        lang_version=(2018, 2),
    )
    outer_tu = lp.tag_inames(outer_tu, {"b": LooptyOmpTag("static")})
    outer_tu, _ = register_lir_callee(outer_tu, csr_row_dot)

    unit = lower_loopy_to_lir_unit(outer_tu)
    assert unit.verify() == []
    assert [c.name for c in unit.callees] == ["csr_row_dot"]

    _, lib = _compile_unit(unit, tmp_path, "spmv_loopy_over_lir_so", openmp=True)
    # Build deterministic 5x6 sparse matrix in CSR format
    dense = np.array(
        [
            [1.0, 0.0, 2.5, 0.0, 0.0, -1.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 3.0, 0.0, -4.0, 1.5, 0.0],
            [2.0, 0.0, 0.0, 0.0, 0.0, 5.0],
            [0.0, -0.5, 1.25, 0.0, 2.0, 0.0],
        ],
        dtype=np.float64,
    )
    rowptr_l = [0]
    colidx_l: list[int] = []
    vals_l: list[float] = []
    for r in range(dense.shape[0]):
        for c in range(dense.shape[1]):
            if dense[r, c] != 0.0:
                colidx_l.append(c)
                vals_l.append(float(dense[r, c]))
        rowptr_l.append(len(colidx_l))

    rowptr = np.array(rowptr_l, dtype=np.int64)
    colidx = np.array(colidx_l, dtype=np.int64)
    vals = np.array(vals_l, dtype=np.float64)
    x = np.array([1.0, -2.0, 3.0, 0.5, -1.5, 4.0], dtype=np.float64)
    y = np.zeros(dense.shape[0], dtype=np.float64)

    lib.spmv_loopy_over_lir(
        dense.shape[0], len(vals), dense.shape[1], rowptr, colidx, vals, x, y
    )
    np.testing.assert_allclose(y, dense @ x, rtol=1e-14, atol=1e-14)


def test_three_level_sandwich_loopy_lir_loopy(tmp_path: Path) -> None:
    """3-level ``loopy -> LIR -> loopy`` sandwich compiled into ONE ``.so`` (< 1e-13).

    - Level 1 (outermost, ``loopy -> LIRTarget``): parallel loop over ``n_panels``.
    - Level 2 (middle, ``LIR``): non-polyhedral ``while`` Newton convergence solver.
    - Level 3 (innermost, ``loopy -> LIRTarget``): 4-point Gauss-Legendre quadrature
      evaluating ``int_0^x (3*t^2 + 1) dt = x^3 + x`` (exact for degree <= 7).
    """
    # Level 3: innermost loopy quadrature kernel
    gl_tu = lp.make_kernel(
        "{[q]: 0 <= q < 4}",
        """
        res[0] = sum(
            q,
            0.5 * x * weights[q] * (3.0 * (0.5 * x * (nodes[q] + 1.0))**2 + 1.0)
        )
        """,
        [
            lp.ValueArg("x", np.float64),
            lp.GlobalArg("nodes", np.float64, (4,)),
            lp.GlobalArg("weights", np.float64, (4,)),
            lp.GlobalArg("res", np.float64, (1,)),
        ],
        name="gl4_integral",
        lang_version=(2018, 2),
    )
    gl_tu = lp.tag_inames(gl_tu, {"q": LooptyUnrollTag(4)})
    gl_unit = lower_loopy_to_lir_unit(gl_tu)
    assert gl_unit.verify() == []

    # Level 2: middle non-polyhedral LIR while Newton solver calling gl4_integral
    newton_lir = LIRKernel(
        name="newton_panel_solve",
        params=(
            LIRParam("rhs_val", F64),
            LIRParam("nodes", F64, (4,), AddressSpace.GLOBAL, readonly=True),
            LIRParam("weights", F64, (4,), AddressSpace.GLOBAL, readonly=True),
            LIRParam("tol", F64),
        ),
        body=(
            LIRAlloc("x", F64, (), AddressSpace.PRIVATE, init=LIRConst(1.0, F64)),
            LIRAlloc("f_buf", F64, (1,), AddressSpace.PRIVATE),
            LIRAlloc("err", F64, (), AddressSpace.PRIVATE, init=LIRConst(1.0, F64)),
            LIRWhile(
                cond=LIRBinary(">", LIRVar("err", F64), LIRVar("tol", F64), BOOL),
                max_iters=64,
                name="newton_iter",
                body=(
                    LIRKernelCall(
                        "gl4_integral",
                        (LIRVar("x", F64), "nodes", "weights", "f_buf"),
                    ),
                    LIRLet(
                        "diff",
                        LIRBinary(
                            "-",
                            LIRLoad(
                                "f_buf",
                                (LIRConst(0, I64),),
                                F64,
                                AddressSpace.PRIVATE,
                            ),
                            LIRVar("rhs_val", F64),
                            F64,
                        ),
                    ),
                    LIRStore(
                        "err",
                        (),
                        LIRCall("abs", (LIRVar("diff", F64),), F64),
                        AddressSpace.PRIVATE,
                    ),
                    LIRLet(
                        "df",
                        LIRBinary(
                            "+",
                            LIRBinary(
                                "*",
                                LIRConst(3.0, F64),
                                LIRBinary("*", LIRVar("x", F64), LIRVar("x", F64), F64),
                                F64,
                            ),
                            LIRConst(1.0, F64),
                            F64,
                        ),
                    ),
                    LIRStore(
                        "x",
                        (),
                        LIRBinary(
                            "-",
                            LIRVar("x", F64),
                            LIRBinary("/", LIRVar("diff", F64), LIRVar("df", F64), F64),
                            F64,
                        ),
                        AddressSpace.PRIVATE,
                    ),
                ),
            ),
            LIRLet("__return__", LIRVar("x", F64), F64),
        ),
        return_type=F64,
    )
    assert verify_lir(newton_lir) == []

    # Level 1: outermost loopy parallel loop over Fin[n_panels]
    outer_tu = lp.make_kernel(
        "{[p]: 0 <= p < n_panels}",
        """
        for p
            out[p] = newton_panel_solve(rhs[p], nodes[:], weights[:], tol)
        end
        """,
        [
            lp.ValueArg("n_panels", np.int64),
            lp.GlobalArg("rhs", np.float64, ("n_panels",)),
            lp.GlobalArg("nodes", np.float64, (4,)),
            lp.GlobalArg("weights", np.float64, (4,)),
            lp.ValueArg("tol", np.float64),
            lp.GlobalArg("out", np.float64, ("n_panels",)),
        ],
        name="solve_all_panels",
        lang_version=(2018, 2),
    )
    outer_tu = lp.tag_inames(outer_tu, {"p": LooptyOmpTag("static")})
    outer_tu, _ = register_lir_callee(
        outer_tu, newton_lir, nested_callees=(gl_unit.kernel,)
    )

    full_unit = lower_loopy_to_lir_unit(outer_tu)
    assert full_unit.verify() == []
    # Topological callee ordering: innermost loopy quad first, then LIR Newton solver!
    assert [c.name for c in full_unit.callees] == [
        "gl4_integral",
        "newton_panel_solve",
    ]

    art, lib = _compile_unit(full_unit, tmp_path, "sandwich3_so", openmp=True)
    assert art.shared_lib_path is not None and art.shared_lib_path.is_file()

    nodes, weights = np.polynomial.legendre.leggauss(4)
    nodes = np.ascontiguousarray(nodes, dtype=np.float64)
    weights = np.ascontiguousarray(weights, dtype=np.float64)
    n_panels = 128
    rhs = np.linspace(0.25, 100.0, n_panels, dtype=np.float64)
    out = np.zeros(n_panels, dtype=np.float64)

    lib.solve_all_panels(n_panels, rhs, nodes, weights, 1e-14, out)
    residual = float(np.max(np.abs(out**3 + out - rhs)))
    assert residual < 1e-13, f"3-level sandwich residual too large: {residual:.3e}"
