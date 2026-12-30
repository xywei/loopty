# SPDX-License-Identifier: MIT
"""Regression tests for LIR frontend & LIRTarget fixes:

1. Specialized ``Const[...]`` sub-``@kernel`` positional arg binding in
   ``lir_frontend`` (``calls.py`` + ``lowerer.py``).
2. Standard C99 ``<math.h>`` builtins (``asinh``, ``acosh``, ``atanh``,
   ``sinh``, ``cosh``, ``tanh``, ``expm1``, ``log1p``, ``cbrt``, ``hypot``,
   ``copysign``, ``fma``) in LIR frontend, ``_c_helpers``, ``emit_c``,
   ``emit_opencl``, ``emit_cuda``, and ``emit_wasm_c``.
3. Parallel-safe ``LIRAtomic`` error reporting for ``__loopty_stage_err`` in
   ``inner_contracts.py`` when ``compose_inner_contracts=True`` runs inside a
   ``parallel=True`` ``LIRFor``.
4. ``LIRTarget`` ``map_subscript_parts`` fallback on ``UnsupportedExpressionError``
   for ``TypeCast`` subscripts.
5. ``LIRTarget`` bitwise ``&``/``|``/``^`` ops and ``u8``/``u16`` scalar types
   across ``LIR``, ``verify_lir``, ``StageBundle``, and all LIR emitters.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from loopty import (
    Arr,
    Const,
    Distinct,
    DType,
    Fin,
    Int,
    Nat,
    Ragged,
    Real,
    Rows,
    Schedule,
    StageBundle,
    dims,
    kernel,
    local_scratch,
    scratch,
    waive,
)
from loopty.backends.lir_emitters import (
    emit_cuda,
    emit_opencl,
    emit_wasm_c,
    emit_wasm_wat,
)
from loopty.backends.lir_target.inner_contracts import compose_stage_with_contracts
from loopty.ir.lir import (
    F32,
    F64,
    I64,
    U8,
    U16,
    U32,
    AddressSpace,
    LIRBinary,
    LIRBufferSlice,
    LIRCall,
    LIRConst,
    LIRFor,
    LIRKernel,
    LIRKernelCall,
    LIRLet,
    LIRLoad,
    LIRParam,
    LIRStore,
    LIRVar,
    emit_c,
    verify_lir,
)
from loopty.math import bit_and, bit_or, bit_xor, lshift, rshift

# ---------------------------------------------------------------------------
# 1. Specialized Const[...] sub-@kernel positional argument binding
# ---------------------------------------------------------------------------


def test_specialized_const_subkernel_positional_binding() -> None:
    """Positional call to a .specialize(Const=...) sub-@kernel binds cleanly."""
    T = DType("T", default=Real)
    (n,) = dims("n")

    @kernel(non_polyhedral=True)
    def fill_basis(
        is_cplx: Const[bool], x: Real, out: Arr[Fin[4], T]
    ) -> None:
        if is_cplx:
            out[0] = T(1.0)
            out[1] = T(x)
            out[2] = T(x * x)
            out[3] = T(x * x * x)
        else:
            out[0] = 1.0
            out[1] = x
            out[2] = x * x
            out[3] = x * x * x

    sub_f64 = fill_basis.specialize(is_cplx=False)
    sub_f32 = fill_basis.specialize({T: np.float32}, is_cplx=True)

    @kernel(non_polyhedral=True)
    def eval_f64(
        xs: Arr[Fin[n], Real],  # noqa: F821
        res: Arr[Fin[n], Real],  # noqa: F821
    ) -> None:
        for i in Fin[n]:
            buf = local_scratch((4,), Real)
            # Positional call omitting the specialized-away Const[bool] param.
            sub_f64(xs[i], buf)
            res[i] = buf[0] + buf[1] + buf[2] + buf[3]

    @kernel(non_polyhedral=True)
    def eval_f32(
        xs: Arr[Fin[n], Real],  # noqa: F821
        res: Arr[Fin[n], np.float32],  # noqa: F821
    ) -> None:
        for i in Fin[n]:
            buf = local_scratch((4,), np.float32)
            sub_f32(xs[i], buf)
            res[i] = buf[0] + buf[1] + buf[2] + buf[3]

    bundle = StageBundle(
        {"eval_f64": Schedule(eval_f64), "eval_f32": Schedule(eval_f32)},
        name="const_sub_pos",
        openmp=False,
        cache=False,
    ).compile()

    xs = np.array([0.5, 1.5, -2.0, 3.0], dtype=np.float64)
    out64 = np.zeros_like(xs)
    out32 = np.zeros(xs.shape, dtype=np.float32)
    bundle.eval_f64(xs, out64)
    bundle.eval_f32(xs, out32)
    expected = 1.0 + xs + xs**2 + xs**3
    np.testing.assert_allclose(out64, expected, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(out32, expected.astype(np.float32), rtol=1e-6)


def test_specialized_const_subkernel_mutates_host_param_buffer() -> None:
    """Host buffer passed positionally after Const param is marked writable."""
    (n,) = dims("n")

    @kernel(non_polyhedral=True)
    def scale_into(
        scale_val: Const[int],
        src: Arr[Fin[n], Real],  # noqa: F821
        dst: Arr[Fin[n], Real],  # noqa: F821
    ) -> None:
        for i in Fin[n]:
            dst[i] = float(scale_val) * src[i]

    scale3 = scale_into.specialize(scale_val=3)

    @kernel(non_polyhedral=True)
    def host(
        src: Arr[Fin[n], Real],  # noqa: F821
        dst: Arr[Fin[n], Real],  # noqa: F821
    ) -> None:
        scale3(src, dst)

    bundle = StageBundle(
        {"host": Schedule(host)},
        name="const_sub_mut_host",
        openmp=False,
        cache=False,
    ).compile()

    src = np.array([1.0, -2.0, 4.5, 7.0], dtype=np.float64)
    dst = np.zeros_like(src)
    bundle.host(src, dst)
    np.testing.assert_allclose(dst, 3.0 * src, rtol=1e-14)


# ---------------------------------------------------------------------------
# 2. C99 math builtins in LIR frontend & all LIR emitters
# ---------------------------------------------------------------------------


def test_lir_frontend_and_c_math_builtins_f64_and_f32() -> None:
    """asinh/acosh/atanh/sinh/cosh/tanh/expm1/log1p/cbrt/hypot/copysign/fma."""
    (n,) = dims("n")

    @kernel(non_polyhedral=True)
    def math_f64(
        x: Arr[Fin[n], Real],  # noqa: F821
        y: Arr[Fin[n], Real],  # noqa: F821
        out: Arr[Fin[n], Real],  # noqa: F821
    ) -> None:
        for i in Fin[n]:
            a = x[i]
            b = y[i]
            v = (
                math.asinh(a)
                + math.acosh(a + 2.0)
                + math.atanh(0.5 * a)
                + math.sinh(a)
                + math.cosh(a)
                + math.tanh(a)
                + math.expm1(a)
                + math.log1p(a)
                + math.cbrt(b)
                + math.hypot(a, b)
                + math.copysign(b, a)
                + math.fma(a, b, 1.0)
            )
            out[i] = v

    @kernel(non_polyhedral=True)
    def math_f32(
        x: Arr[Fin[n], np.float32],  # noqa: F821
        y: Arr[Fin[n], np.float32],  # noqa: F821
        out: Arr[Fin[n], np.float32],  # noqa: F821
    ) -> None:
        for i in Fin[n]:
            a = x[i]
            b = y[i]
            v = (
                math.asinh(a)
                + math.acosh(a + np.float32(2.0))
                + math.atanh(np.float32(0.5) * a)
                + math.sinh(a)
                + math.cosh(a)
                + math.tanh(a)
                + math.expm1(a)
                + math.log1p(a)
                + math.cbrt(b)
                + math.hypot(a, b)
                + math.copysign(b, a)
                + math.fma(a, b, np.float32(1.0))
            )
            out[i] = v

    bundle = StageBundle(
        {"math_f64": Schedule(math_f64), "math_f32": Schedule(math_f32)},
        name="lir_math_builtins",
        openmp=False,
        cache=False,
    ).compile()

    xs = np.array([-0.4, 0.0, 0.25, 0.75], dtype=np.float64)
    ys = np.array([1.5, -2.0, 3.0, -0.5], dtype=np.float64)
    out64 = np.zeros_like(xs)
    bundle.math_f64(xs, ys, out64)
    ref64 = (
        np.arcsinh(xs)
        + np.arccosh(xs + 2.0)
        + np.arctanh(0.5 * xs)
        + np.sinh(xs)
        + np.cosh(xs)
        + np.tanh(xs)
        + np.expm1(xs)
        + np.log1p(xs)
        + np.cbrt(ys)
        + np.hypot(xs, ys)
        + np.copysign(ys, xs)
        + (xs * ys + 1.0)
    )
    np.testing.assert_allclose(out64, ref64, rtol=1e-12, atol=1e-12)

    xs32 = xs.astype(np.float32)
    ys32 = ys.astype(np.float32)
    out32 = np.zeros_like(xs32)
    bundle.math_f32(xs32, ys32, out32)
    np.testing.assert_allclose(out32, ref64.astype(np.float32), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("dtype,sfx", [(F64, ""), (F32, "f")])
def test_lir_emitters_handle_c99_math_builtins(dtype, sfx: str) -> None:
    """emit_c, emit_opencl, emit_cuda, emit_wasm_c emit all new C99 builtins."""
    unary_fns = (
        "asinh",
        "acosh",
        "atanh",
        "sinh",
        "cosh",
        "tanh",
        "expm1",
        "log1p",
        "cbrt",
    )
    binary_fns = ("hypot", "copysign")
    n = LIRVar("n", I64)
    i = LIRVar("i", I64)
    a = LIRLoad("x", (i,), dtype)
    b = LIRLoad("y", (i,), dtype)

    expr = LIRCall(unary_fns[0], (a,), dtype)
    for fn in unary_fns[1:]:
        expr = LIRBinary("+", expr, LIRCall(fn, (a,), dtype), dtype)
    for fn in binary_fns:
        expr = LIRBinary("+", expr, LIRCall(fn, (a, b), dtype), dtype)

    knl = LIRKernel(
        name=f"math_emit_{dtype.scalar}",
        params=(
            LIRParam("n", I64),
            LIRParam("x", dtype, (n,), AddressSpace.GLOBAL, readonly=True),
            LIRParam("y", dtype, (n,), AddressSpace.GLOBAL, readonly=True),
            LIRParam("out", dtype, (n,), AddressSpace.GLOBAL, readonly=False),
        ),
        body=(
            LIRFor(
                "i",
                0,
                n,
                body=(LIRStore("out", (i,), expr, AddressSpace.GLOBAL),),
            ),
        ),
    )
    assert verify_lir(knl) == []

    c_src = emit_c(knl)
    cuda_src = emit_cuda(knl)
    ocl_src = emit_opencl(knl)
    wasm_src = emit_wasm_c(knl)

    for fn in (*unary_fns, *binary_fns):
        assert f"{fn}{sfx}(" in c_src
        assert f"{fn}{sfx}(" in cuda_src
        assert f"{fn}(" in ocl_src
        assert f"__builtin_{fn}{sfx}(" in wasm_src


# ---------------------------------------------------------------------------
# 3. Parallel-safe __loopty_stage_err in inner_contracts.py
# ---------------------------------------------------------------------------


def test_stage_bundle_parallel_dynamic_scratch_subkernel_inner_contracts() -> None:
    """Exact #956 reproducer: dynamic local_scratch sub-kernel inside parallel loop."""
    n_d, m_d = dims("n m")

    @kernel(non_polyhedral=True)
    def sub(p: Int, buf: Arr[Fin[m_d], Real]) -> None:  # noqa: F821
        for k in range(p + 1):
            buf[k] = float(k)

    @kernel(non_polyhedral=True)
    def host(order: Int, out: Arr[Fin[n_d], Real]) -> None:  # noqa: F821
        n_modes = (order + 1) * (order + 1)
        for b in Fin[n_d]:
            buf = local_scratch((n_modes,), Real)
            sub(order, buf)
            out[b] = buf[order]

    s = Schedule(host).parallelize_disjoint("b", waive_reason="disjoint")
    bundle = StageBundle(
        {"host": s}, name="repro_par_inner_contracts", openmp=True, cache=False
    ).compile()

    out = np.zeros(16, dtype=np.float64)
    bundle.host(4, out)
    np.testing.assert_allclose(out, np.full(16, 4.0))


@pytest.mark.parametrize("openmp", [False, True])
def test_parallel_inner_contract_catches_oob_without_data_race(
    tmp_path: Path, openmp: bool
) -> None:
    """Unprovable parallel inner-call check uses LIRAtomic and catches OOB."""

    @kernel
    def box_copy(
        q: Nat,
        src: Arr[Fin[q], Real],  # noqa: F821
        out: Arr[Fin[q], Real],  # noqa: F821
    ):
        for k in Fin[q]:
            out[k] = 3.0 * src[k]

    n_boxes = LIRVar("n_boxes", I64)
    q = LIRVar("q", I64)
    total_len = LIRVar("total_len", I64)
    b = LIRVar("b", I64)
    off_b = LIRVar("off_b", I64)

    host = LIRKernel(
        name="par_sparse_stage",
        params=(
            LIRParam("n_boxes", I64),
            LIRParam("q", I64),
            LIRParam("total_len", I64),
            LIRParam("offsets", I64, (n_boxes,), AddressSpace.GLOBAL, readonly=True),
            LIRParam("src", F64, (n_boxes, q), AddressSpace.GLOBAL, readonly=True),
            LIRParam("out", F64, (total_len,), AddressSpace.GLOBAL, readonly=False),
        ),
        body=(
            LIRFor(
                var="b",
                start=0,
                stop=n_boxes,
                parallel=True,
                body=(
                    LIRLet("off_b", LIRLoad("offsets", (b,), I64), I64),
                    LIRKernelCall(
                        "box_copy",
                        (
                            q,
                            LIRBufferSlice("src", indices=(b,)),
                            LIRBufferSlice("out", offset=off_b, extent=(q,)),
                        ),
                    ),
                ),
            ),
        ),
    )

    composed = compose_stage_with_contracts(
        host,
        polyhedral_callees={"box_copy": Schedule(box_copy, target="c")},
    )
    assert verify_lir(composed.kernel) == []
    c_src = composed.emit_c(openmp=openmp)
    assert "/* atomic_xchg */" in c_src
    if openmp:
        assert "#pragma omp atomic write" in c_src

    art = composed.build_library(
        tmp_path / f"par_stage_omp_{int(openmp)}",
        name=f"par_stage_omp_{int(openmp)}",
        openmp=openmp,
        opt_level=2,
        march_native=False,
    )
    lib = art.load()

    nb, qv = 8, 4
    tot = nb * qv
    src = np.arange(nb * qv, dtype=np.float64).reshape(nb, qv)
    good_off = np.arange(0, tot, qv, dtype=np.int64)
    out = np.zeros(tot, dtype=np.float64)
    assert lib.par_sparse_stage(nb, qv, tot, good_off, src, out) == 0
    np.testing.assert_allclose(out, (3.0 * src).ravel(), rtol=1e-14)

    bad_off = good_off.copy()
    bad_off[3] = tot - qv + 1
    padded = np.full(tot + 16, -999.0, dtype=np.float64)
    out_view = padded[8 : 8 + tot]
    out_view[:] = 0.0
    status = lib.par_sparse_stage(nb, qv, tot, bad_off, src, out_view)
    assert status != 0
    np.testing.assert_array_equal(padded[:8], -999.0)
    np.testing.assert_array_equal(padded[8 + tot :], -999.0)


# ---------------------------------------------------------------------------
# 4. LIRTarget map_subscript_parts fallback on TypeCast subscripts (#959)
# ---------------------------------------------------------------------------


def test_lirtarget_typecast_subscript_in_stage_bundle() -> None:
    """Exact #959 reproducer: TypeCast subscript inside ragged loop lowers cleanly."""
    nb, nl, ne = dims("nb nl ne")
    rm = Ragged("rm")

    @kernel
    def ring_zero(
        idx: Arr[Fin[nl], rm, Distinct[Fin[ne]]],  # noqa: F821
        out: Arr[Fin[nb], Fin[ne], Real],  # noqa: F821
    ):
        for b in out.dom:
            for j in idx.dom:
                if idx.dom[j].size > 0:
                    st = idx[j, 0]
                    if st + idx.dom[j].size <= ne:
                        for r in idx.dom[j]:
                            out[b, st + r] = 0.0

    with waive("in-bounds:ring_zero:S0:write:out[b, idx[j, 0] + r]", reason="guarded"):
        bundle = StageBundle(
            {"ring_zero": Schedule(ring_zero, target="c").parallel(ring_zero.b)},
            name="repro_typecast_subscript",
            openmp=False,
            cache=False,
        ).compile()

    idx_offsets = np.array([0, 2, 2, 5], dtype=np.int32)
    idx_values = np.array([1, 2, 4, 5, 6], dtype=np.int32)
    out = np.ones((3, 8), dtype=np.float64)
    bundle.ring_zero(Rows(idx_values, offsets=idx_offsets), out)
    expected = np.ones((3, 8), dtype=np.float64)
    expected[:, [1, 2, 4, 5, 6]] = 0.0
    np.testing.assert_array_equal(out, expected)


# ---------------------------------------------------------------------------
# 5. LIRTarget bitwise & / | / ^ and u8 / u16 scalar types (#959)
# ---------------------------------------------------------------------------


def test_lirtarget_bitwise_ops_and_u8_u16_stage_bundle() -> None:
    """Bitwise &, |, ^ and uint8/uint16 arrays lower & execute via StageBundle."""
    (n,) = dims("n")

    @kernel
    def u8_parity_and_mask(
        flags: Arr[Fin[n], np.uint8],  # noqa: F821
        mask: Arr[Fin[n], np.uint8],  # noqa: F821
        out: Arr[Fin[n], np.uint8],  # noqa: F821
    ):
        for i in Fin[n]:
            out[i] = bit_and(
                bit_xor(
                    bit_and(flags[i], np.uint8(0x0F)),
                    bit_or(mask[i], np.uint8(0x03)),
                ),
                np.uint8(0xFF),
            )

    @kernel
    def u16_bit_unpack(
        bits: Arr[Fin[n], np.uint16],  # noqa: F821
        out: Arr[Fin[n], np.uint32],  # noqa: F821
    ):
        for i in Fin[n]:
            h = np.uint32(0) + bits[i]
            sign = lshift(bit_and(h, np.uint32(0x8000)), np.uint32(16))
            exp = lshift(
                bit_and(rshift(h, np.uint32(10)), np.uint32(0x1F)), np.uint32(23)
            )
            mant = lshift(bit_and(h, np.uint32(0x03FF)), np.uint32(13))
            out[i] = bit_or(bit_or(sign, exp), mant)

    bundle = StageBundle(
        {
            "u8_parity": Schedule(u8_parity_and_mask, target="c"),
            "u16_unpack": Schedule(u16_bit_unpack, target="c"),
        },
        name="repro_bitwise_u8_u16",
        openmp=False,
        cache=False,
    ).compile()

    flags = np.array([0x00, 0x05, 0x1A, 0xFF, 0xA3], dtype=np.uint8)
    mask = np.array([0x00, 0x0C, 0x05, 0xF0, 0x08], dtype=np.uint8)
    out_u8 = np.zeros_like(flags)
    bundle.u8_parity(flags, mask, out_u8)
    ref_u8 = ((flags & np.uint8(0x0F)) ^ (mask | np.uint8(0x03))).astype(np.uint8)
    np.testing.assert_array_equal(out_u8, ref_u8)

    bits = np.array([0x0000, 0x3C00, 0xBC00, 0x4200, 0x7BFF], dtype=np.uint16)
    out_u32 = np.zeros(bits.shape, dtype=np.uint32)
    bundle.u16_unpack(bits, out_u32)
    h32 = bits.astype(np.uint32)
    ref_u32 = (
        ((h32 & np.uint32(0x8000)) << np.uint32(16))
        | (((h32 >> np.uint32(10)) & np.uint32(0x1F)) << np.uint32(23))
        | ((h32 & np.uint32(0x03FF)) << np.uint32(13))
    )
    np.testing.assert_array_equal(out_u32, ref_u32)


def test_lir_u8_u16_and_bitwise_verify_and_emitters() -> None:
    """verify_lir and all LIR emitters support u8, u16, and bitwise &, |, ^."""
    n = LIRVar("n", I64)
    i = LIRVar("i", I64)
    knl = LIRKernel(
        name="bit_u8_u16",
        params=(
            LIRParam("n", I64),
            LIRParam("a", U8, (n,), AddressSpace.GLOBAL, readonly=True),
            LIRParam("b", U16, (n,), AddressSpace.GLOBAL, readonly=True),
            LIRParam("out", U16, (n,), AddressSpace.GLOBAL, readonly=False),
        ),
        body=(
            LIRFor(
                "i",
                0,
                n,
                body=(
                    LIRLet(
                        "x",
                        LIRBinary(
                            "&",
                            LIRLoad("a", (i,), U8),
                            LIRConst(15, U8),
                            U8,
                        ),
                        U8,
                    ),
                    LIRLet(
                        "y",
                        LIRBinary(
                            "^",
                            LIRBinary(
                                "|",
                                LIRLoad("b", (i,), U16),
                                LIRConst(3, U16),
                                U16,
                            ),
                            LIRConst(1, U16),
                            U16,
                        ),
                        U16,
                    ),
                    LIRStore("out", (i,), LIRVar("y", U16), AddressSpace.GLOBAL),
                ),
            ),
        ),
    )
    assert verify_lir(knl) == []

    c_src = emit_c(knl)
    assert "uint8_t" in c_src and "uint16_t" in c_src
    assert "&" in c_src and "|" in c_src and "^" in c_src

    ocl_src = emit_opencl(knl)
    assert "uchar" in ocl_src and "ushort" in ocl_src

    cuda_src = emit_cuda(knl)
    assert "uint8_t" in cuda_src and "uint16_t" in cuda_src

    wasm_c_src = emit_wasm_c(knl)
    assert "uint8_t" in wasm_c_src and "uint16_t" in wasm_c_src

    wat_src = emit_wasm_wat(knl)
    assert "i32.load8_u" in wat_src
    assert "i32.load16_u" in wat_src
    assert "i32.store16" in wat_src
    assert "i32.and" in wat_src and "i32.or" in wat_src and "i32.xor" in wat_src

    # Verify bitwise ops reject float operands in verify_lir.
    bad_knl = LIRKernel(
        name="bad_bit_f64",
        params=(
            LIRParam("x", F64),
            LIRParam("out", U32, (LIRConst(1, I64),), AddressSpace.GLOBAL),
        ),
        body=(
            LIRLet("bad", LIRBinary("&", LIRVar("x", F64), LIRVar("x", F64), F64), F64),
        ),
    )
    errs = verify_lir(bad_knl)
    assert any("bitwise op '&' requires integer operands" in e for e in errs)


# ---------------------------------------------------------------------------
# 6. Signed negative Int scalar params in compiled entry check (#962)
# ---------------------------------------------------------------------------


def test_entry_check_allows_negative_signed_int_non_size_param() -> None:
    """Exact #962 reproducer: negative Int scalar param accepted cleanly."""
    (n,) = dims("n")

    @kernel(non_polyhedral=True)
    def signed_int_param_repro(
        direction: Int,
        x: Arr[Fin[n], Real],  # noqa: F821
        out: Arr[Fin[n], Real],  # noqa: F821
    ) -> None:
        if direction >= 0:
            for i in Fin[n]:
                out[i] = x[i]
        else:
            for i in Fin[n]:
                out[i] = -x[i]

    sb = StageBundle(
        {"f": Schedule(signed_int_param_repro)},
        name="repro_neg_int",
        openmp=False,
        native=False,
        cache=False,
    ).compile()
    x = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    out = np.zeros(3, dtype=np.float64)

    sb["f"](direction=1, x=x, out=out)
    np.testing.assert_allclose(out, x)

    sb["f"](direction=-1, x=x, out=out)
    np.testing.assert_allclose(out, -x)


def test_stage_bundle_parallel_select_scratch_subkernel() -> None:
    """Exact #963 reproducer: LIRSelect dynamic scratch inside parallel loop."""
    n, m = dims("n m")

    @kernel(non_polyhedral=True)
    def sub_fill(buf: Arr[Fin[m], Real]) -> None:  # noqa: F821
        buf[0] = 1.0

    @kernel(non_polyhedral=True)
    def par_host(
        flag: Int, p: Int, out: Arr[Fin[n], Real]  # noqa: F821
    ) -> None:
        p1 = (p + 1) if flag == 2 else p
        sz = p1 + 2
        for i in Fin[n]:
            buf = local_scratch((sz,), Real, init=None)
            sub_fill(buf)
            out[i] = buf[0]

    sb = StageBundle(
        {"h": Schedule(par_host).parallelize_disjoint("i")},
        name="repro_par_select_scratch",
        openmp=True,
        cache=False,
    ).compile()
    out = np.zeros(8, dtype=np.float64)
    sb["h"](2, 3, out)
    np.testing.assert_allclose(out, np.ones(8))


# ---------------------------------------------------------------------------
# 7. Sub-kernel LIR lowering & AST/anchor caching (#965)
# ---------------------------------------------------------------------------


def test_lower_callee_reuses_lir_cache_and_ast_cache(monkeypatch) -> None:
    """Shared sub-@kernel lowering reuses _lir_lowered_cache & AST parse cache."""
    import inspect

    from loopty.ir.lir_frontend import detect as detect_mod
    from loopty.ir.lir_frontend import lowerer as lowerer_mod

    (n,) = dims("n")

    @kernel(non_polyhedral=True)
    def leaf_helper(x: Real) -> Real:
        return x * x + 1.0

    @kernel(non_polyhedral=True)
    def mid_helper(x: Real) -> Real:
        return leaf_helper(x) + leaf_helper(x + 1.0)

    @kernel(non_polyhedral=True)
    def top_a(
        xs: Arr[Fin[n], Real],  # noqa: F821
        out: Arr[Fin[n], Real],  # noqa: F821
    ) -> None:
        for i in Fin[n]:
            out[i] = mid_helper(xs[i]) + leaf_helper(xs[i])

    @kernel(non_polyhedral=True)
    def top_b(
        xs: Arr[Fin[n], Real],  # noqa: F821
        out: Arr[Fin[n], Real],  # noqa: F821
    ) -> None:
        for i in Fin[n]:
            out[i] = mid_helper(xs[i]) * 2.0

    # Track lower_kernel_ast_to_lir calls and detect.inspect.getsourcelines:
    # each callee must be lowered and parsed at most once across nested calls!
    lowered_fns: list[str] = []
    real_lower = lowerer_mod.lower_kernel_ast_to_lir

    def tracking_lower(kernel_obj, *args, **kwargs):
        lowered_fns.append(getattr(kernel_obj, "__name__", repr(kernel_obj)))
        return real_lower(kernel_obj, *args, **kwargs)

    monkeypatch.setattr(lowerer_mod, "lower_kernel_ast_to_lir", tracking_lower)

    parsed_fns: list[str] = []
    real_extract = detect_mod.extract_source_anchors

    def tracking_extract(source, *args, **kwargs):
        if isinstance(source, str):
            for nm in ("leaf_helper", "mid_helper", "top_a", "top_b"):
                if f"def {nm}(" in source:
                    parsed_fns.append(nm)
        return real_extract(source, *args, **kwargs)

    monkeypatch.setattr(detect_mod, "extract_source_anchors", tracking_extract)

    lowered_a = top_a.to_lir()
    assert leaf_helper._lir_lowered_cache is not None
    assert mid_helper._lir_lowered_cache is not None
    assert lowered_fns.count("leaf_helper") == 1
    assert lowered_fns.count("mid_helper") == 1
    assert parsed_fns.count("leaf_helper") <= 1
    assert parsed_fns.count("mid_helper") <= 1
    assert detect_mod._get_func_ast_and_anchors(
        leaf_helper
    ) is detect_mod._get_func_ast_and_anchors(leaf_helper)

    # Second host lowering calling the same shared callees must NOT re-read
    # source lines or re-lower already-cached callees.
    read_fns: list[str] = []
    real_getsourcelines = inspect.getsourcelines

    def tracking_getsourcelines(obj):
        read_fns.append(getattr(obj, "__name__", repr(obj)))
        return real_getsourcelines(obj)

    monkeypatch.setattr(inspect, "getsourcelines", tracking_getsourcelines)
    lowered_b = top_b.to_lir()
    assert lowered_a.kernel.name == "top_a"
    assert lowered_b.kernel.name == "top_b"
    assert lowered_fns.count("leaf_helper") == 1
    assert lowered_fns.count("mid_helper") == 1
    assert "leaf_helper" not in read_fns
    assert "mid_helper" not in read_fns


# ---------------------------------------------------------------------------
# 8. Negative-step & symbolic-step LIRFor / range(...) (#968 / #970)
# ---------------------------------------------------------------------------


def test_negative_and_symbolic_step_range_in_lir_kernel() -> None:
    """Exact #968 reproducer + step=-2 + symbolic positive/negative step."""
    (n_d,) = dims("n_d")

    @kernel(non_polyhedral=True)
    def rev_fill(out: Arr[Fin[n_d], Real]) -> None:  # noqa: F821
        for i in range(n_d - 1, -1, -1):
            out[i] = float(i + 1)

    @kernel(non_polyhedral=True)
    def rev_step2(out: Arr[Fin[n_d], Real]) -> None:  # noqa: F821
        for i in range(n_d - 1, -1, -2):
            out[i] = float(i + 10)

    @kernel(non_polyhedral=True)
    def sym_step(
        start: Int,
        stop: Int,
        step: Int,
        out: Arr[Fin[n_d], Real],  # noqa: F821
    ) -> None:
        acc = 0.0
        for i in range(start, stop, step):
            acc = acc * 10.0 + float(i + 1)
            out[i] = acc

    bundle = StageBundle(
        {
            "rev": Schedule(rev_fill, target="c"),
            "rev2": Schedule(rev_step2, target="c"),
            "sym": Schedule(sym_step, target="c"),
        },
        name="repro_neg_step",
        openmp=False,
        cache=False,
    ).compile()

    y = np.zeros(4, dtype=np.float64)
    bundle["rev"](y)
    np.testing.assert_allclose(y, [1.0, 2.0, 3.0, 4.0])

    y2 = np.zeros(5, dtype=np.float64)
    bundle["rev2"](y2)
    np.testing.assert_allclose(y2, [10.0, 0.0, 12.0, 0.0, 14.0])

    # Symbolic negative step: visits i = 3, 2, 1, 0 in order!
    ys_neg = np.zeros(4, dtype=np.float64)
    bundle["sym"](3, -1, -1, ys_neg)
    np.testing.assert_allclose(ys_neg, [4321.0, 432.0, 43.0, 4.0])

    # Symbolic positive step: visits i = 0, 2 in order!
    ys_pos = np.zeros(4, dtype=np.float64)
    bundle["sym"](0, 4, 2, ys_pos)
    np.testing.assert_allclose(ys_pos, [1.0, 0.0, 13.0, 0.0])

    # Symbolic negative step with empty range (start <= stop): 0 iterations!
    ys_empty = np.zeros(4, dtype=np.float64)
    bundle["sym"](0, 4, -1, ys_empty)
    np.testing.assert_allclose(ys_empty, [0.0, 0.0, 0.0, 0.0])


def test_symbolic_step_lir_for_all_emitters() -> None:
    """Symbolic LIRFor.step emits signed condition across all 5 LIR emitters."""
    n = LIRVar("n", I64)
    step = LIRVar("step", I64)
    i = LIRVar("i", I64)
    knl = LIRKernel(
        name="sym_step_lir",
        params=(
            LIRParam("n", I64),
            LIRParam("step", I64),
            LIRParam("out", F64, (n,), AddressSpace.GLOBAL, readonly=False),
        ),
        body=(
            LIRFor(
                "i",
                LIRConst(0, I64),
                n,
                step=step,
                body=(LIRStore("out", (i,), LIRConst(1.0, F64)),),
            ),
        ),
    )
    assert verify_lir(knl) == []
    for src in (emit_c(knl), emit_cuda(knl), emit_opencl(knl), emit_wasm_c(knl)):
        assert "> 0 ?" in src and "< 0 &&" in src
    wat = emit_wasm_wat(knl)
    assert "i64.gt_s" in wat and "i64.le_s" in wat


# ---------------------------------------------------------------------------
# 9. Peeled parallel loop with ragged-length scalar temp (#972 / #974)
# ---------------------------------------------------------------------------


def test_ragged_split_peel_parallel_privatizes_scalar_temp() -> None:
    """Exact #972 reproducer: .split(b, 4, tail='peel').parallel(b.outer) passes."""
    nb, nl, ne = dims("nb nl ne")
    rm = Ragged("rm")

    @kernel
    def ragged_split_repro(
        idx: Arr[Fin[nl], rm, Distinct[Fin[ne]]],  # noqa: F821
        out: Arr[Fin[nb], Fin[ne], Real],  # noqa: F821
    ):
        for b in out.dom:
            for j in idx.dom:
                for r in idx.dom[j]:
                    out[b, idx[j, r]] = 0.0

    sched = (
        Schedule(ragged_split_repro, target="c")
        .split(ragged_split_repro.b, 4, tail="peel")
        .parallel(ragged_split_repro.b.outer)
    )
    bundle = StageBundle(
        {"ragged_split": sched},
        name="repro_ragged_peel_par",
        openmp=True,
        cache=False,
    ).compile()

    idx_offsets = np.array([0, 2, 2, 4], dtype=np.int32)
    idx_values = np.array([1, 3, 5, 6], dtype=np.int32)
    out = np.ones((7, 8), dtype=np.float64)
    bundle.ragged_split(Rows(idx_values, offsets=idx_offsets), out)
    expected = np.ones((7, 8), dtype=np.float64)
    expected[:, [1, 3, 5, 6]] = 0.0
    np.testing.assert_array_equal(out, expected)


# ---------------------------------------------------------------------------
# 10. RuntimeBoundsChecker._check_concrete with Rows + UndecidedFact (#978)
# ---------------------------------------------------------------------------


def test_runtime_bounds_checker_accepts_rows_with_undecided_fact() -> None:
    """Exact #978 reproducer: StageBundle + Rows + UndecidedFact runs cleanly."""
    (n,) = dims("n")
    row = Ragged("row")

    @kernel
    def rows_undecided_repro(
        cols: Arr[Fin[n], row, Fin[n]],  # noqa: F821
        x: Arr[Fin[n], Real],  # noqa: F821
        out: Arr[Fin[n], Real],  # noqa: F821
        *,
        cap: Const[int] = 16,
    ):
        if n <= cap:
            buf = scratch((cap,), dtype=Real)
            for i0 in x.dom:
                buf[i0] = x[i0]
            for i in cols.dom:
                out[i] = 0.0
                for j in cols.dom[i]:
                    c = cols[i, j]
                    if c < cap:
                        out[i] += buf[c]

    with waive(
        "in-bounds:rows_undecided_repro__cap_16:S3:read:buf[cols[i, j]]",
        reason="guarded",
    ):
        b = StageBundle(
            {"f": Schedule(rows_undecided_repro.specialize(cap=16), target="c")},
            name="repro_rows_undecided",
            openmp=False,
            cache=False,
        ).compile()

    cols = Rows(
        np.array([0, 1, 1, 0], dtype=np.int32),
        offsets=np.array([0, 2, 4], dtype=np.int64),
    )
    x = np.array([10.0, 20.0], dtype=np.float64)
    out = np.zeros(2, dtype=np.float64)
    b["f"].bind(cols=cols, x=x, out=out)()
    np.testing.assert_allclose(out, [30.0, 30.0])


# ---------------------------------------------------------------------------
# 11. CachedLIRCKernel.checking_once & auto_checking_once on StageBundle
# ---------------------------------------------------------------------------


def test_cached_lir_c_kernel_checking_once_and_auto_checking_once() -> None:
    """checking_once / auto_checking_once preserve StageBundle ragged metadata."""
    from unittest.mock import patch

    import loopty.backends._lir_call_plan as lcp

    n, m = dims("n m")
    r = Ragged("r")

    @kernel
    def gather_rag(
        idx: Arr[Fin[n], r, Fin[m]],  # noqa: F821
        x: Arr[Fin[m], Real],  # noqa: F821
        out: Arr[Fin[n], Real],  # noqa: F821
    ):
        for i in out.dom:
            out[i] = 0.0
            for j in idx.dom[i]:
                out[i] += x[idx[i, j]]

    bundle = StageBundle(
        {"g": Schedule(gather_rag, target="c", sizes={"n": 2})},
        name="repro_checking_once",
        openmp=False,
        cache=False,
    ).compile()

    idx = Rows(
        np.array([0, 1, 1], dtype=np.int32),
        offsets=np.array([0, 2, 3], dtype=np.int64),
    )
    x = np.array([1.0, 2.0], dtype=np.float64)

    # 1. Explicit checking_once("idx") preserves ragged map & size hints
    g_once = bundle["g"].checking_once("idx")
    assert getattr(g_once, "_ragged_offsets_map", None) == {"idx": "off_r"}
    assert getattr(g_once, "_size_hints", None) == {"n": 2}
    assert g_once._call_plan._has_active_value_checks is False
    out1 = np.zeros(2, dtype=np.float64)
    bound_once = g_once.bind(idx=idx, x=x, out=out1)
    assert bound_once._has_value_checks is False
    with patch.object(
        lcp, "_run_slow_lir_validation", wraps=lcp._run_slow_lir_validation
    ) as spy:
        bound_once()
        bound_once()
        assert spy.call_count == 0
    np.testing.assert_allclose(out1, [3.0, 2.0])

    # 2. auto_checking_once() memoizes read-only checked inputs & still catches OOB
    g_auto = bundle["g"].auto_checking_once()
    assert getattr(g_auto, "_ragged_offsets_map", None) == {"idx": "off_r"}
    assert getattr(g_auto, "_size_hints", None) == {"n": 2}
    assert g_auto._call_plan._has_active_value_checks is False
    assert "out" not in g_auto._static_inputs
    out2 = np.zeros(2, dtype=np.float64)
    bound_auto = g_auto.bind(idx=idx, x=x, out=out2)
    assert bound_auto._has_value_checks is False
    with patch.object(
        lcp, "_run_slow_lir_validation", wraps=lcp._run_slow_lir_validation
    ) as spy:
        bound_auto()
        bound_auto()
        assert spy.call_count == 0
    np.testing.assert_allclose(out2, [3.0, 2.0])

    bad_idx = Rows(
        np.array([0, 99, 1], dtype=np.int32),
        offsets=np.array([0, 2, 3], dtype=np.int64),
    )
    with pytest.raises(ValueError):
        g_auto.bind(idx=bad_idx, x=x, out=out2)
