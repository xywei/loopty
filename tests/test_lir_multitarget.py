# SPDX-License-Identifier: MIT
"""Tests for Phase 2B multi-target zero-loopy LIR emitters (RFC #971).

Covers:
- End-to-end ``@kernel -> Term -> lower_term_to_lir -> verify_lir -> emit_*``
  across 1D stencil, matvec, reductions, ReLU, and shared-memory/barrier/atomic
  LIR kernels.
- Structural verification of OpenCL C, CUDA C++, freestanding WASM C99 (+
  AST-driven ``wasm_simd128.h`` intrinsics), and WASM WAT outputs.
- Live C99 and live PyOpenCL compile/execute numerical parity (with graceful
  skip when no compatible OpenCL device is available).
- Capability-gate refusals (``supports_fp64=False``, ``supports_shared_mem=False``)
  and ``BackendRegistry`` / ``LIRTargetAdapter`` integration.
- Static AST and fresh-subprocess zero-``loopy`` / zero-``islpy`` / zero-``re``
  import isolation guards.
"""

from __future__ import annotations

import ast
import ctypes
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from lanky.prelude import Real

from loopty import Arr, Fin, kernel, reduce_max, reduce_sum
from loopty.backends.lir_emitters import (
    LIRCapabilityError,
    LIRTargetAdapter,
    LIRVerificationError,
    analyze_kernel_features,
    emit_cuda,
    emit_for_target,
    emit_opencl,
    emit_target,
    emit_wasm_c,
    emit_wasm_wat,
    validate_target_compatibility,
)
from loopty.backends.protocol import (
    OPENCL_CAPS,
    Backend,
    BackendRegistry,
    TargetCaps,
)
from loopty.ir.lir import (
    BOOL,
    F32,
    F64,
    I32,
    I64,
    AddressSpace,
    LIRAlloc,
    LIRAtomic,
    LIRBarrier,
    LIRBinary,
    LIRCall,
    LIRConst,
    LIRFor,
    LIRIf,
    LIRKernel,
    LIRLet,
    LIRLoad,
    LIRParam,
    LIRSelect,
    LIRStore,
    LIRVar,
    lower_term_to_lir,
    verify_lir,
)

REPO_SRC = Path(__file__).resolve().parents[1] / "src"


# ---------------------------------------------------------------------------
# Helpers: C99 shared-library compilation & optional PyOpenCL device probe
# ---------------------------------------------------------------------------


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


def _get_opencl_ctx_queue(*, require_fp64: bool = True) -> tuple[Any, Any, Any]:
    """Return ``(cl, ctx, queue)`` for an available OpenCL device or skip."""
    try:
        import pyopencl as cl
    except ImportError:
        pytest.skip("pyopencl not installed")

    candidates: list[Any] = []
    try:
        for plat in cl.get_platforms():
            for dev in plat.get_devices():
                if require_fp64:
                    exts = getattr(dev, "extensions", "") or ""
                    has_fp64 = (
                        "cl_khr_fp64" in exts
                        or "cl_amd_fp64" in exts
                        or getattr(dev, "double_fp_config", 0) != 0
                    )
                    if not has_fp64:
                        continue
                candidates.append(dev)
    except Exception as exc:  # pragma: no cover - platform/driver specific
        pytest.skip(f"OpenCL device query failed: {exc}")

    if not candidates:
        pytest.skip("No compatible OpenCL device available")

    # Prefer CPU (e.g., PoCL) when available for deterministic CI/local runs.
    candidates.sort(key=lambda d: 0 if (d.type & cl.device_type.CPU) else 1)
    for dev in candidates:
        try:
            ctx = cl.Context([dev])
            queue = cl.CommandQueue(ctx)
            return cl, ctx, queue
        except Exception:
            continue
    pytest.skip("Unable to create OpenCL context on any available device")


def _parens_balanced(text: str) -> bool:
    depth = 0
    for line in text.splitlines():
        code = line.split(";;", 1)[0]
        for ch in code:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth < 0:
                    return False
    return depth == 0


# ---------------------------------------------------------------------------
# Sample @kernel definitions & constructed LIR kernels
# ---------------------------------------------------------------------------


@kernel
def _mt_stencil_1d(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):  # noqa: F821
    for i in y.dom:
        if 0 < i and i < y.dom.size - 1:
            y[i] = 0.25 * x[i - 1] + 0.5 * x[i] + 0.25 * x[i + 1]
        else:
            y[i] = x[i]


@kernel
def _mt_matvec(
    A: Arr[Fin[m], Fin[n], Real],  # noqa: F821
    x: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[m], Real],  # noqa: F821
):
    for i in y.dom:
        y[i] = reduce_sum(A[i, j] * x[j] for j in x.dom)


@kernel
def _mt_vec_sum(x: Arr[Fin[n], Real], out: Arr[Fin[1], Real]):  # noqa: F821
    out[0] = reduce_sum(x[i] for i in x.dom)


@kernel
def _mt_vec_max(x: Arr[Fin[n], Real], out: Arr[Fin[1], Real]):  # noqa: F821
    if x.dom.size > 0:
        out[0] = reduce_max(x[i] for i in x.dom)


@kernel
def _mt_relu(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):  # noqa: F821
    for i in y.dom:
        if x[i] > 0.0:
            y[i] = x[i]
        else:
            y[i] = 0.0


def _make_shared_barrier_atomic_kernel(*, static_tile: bool = True) -> LIRKernel:
    """Build a valid LIR kernel exercising SHARED alloc, barrier, parallel, atomic."""
    n = LIRVar("n", I64)
    i = LIRVar("i", I64)
    tile_extent = LIRConst(64, I64) if static_tile else n
    return LIRKernel(
        name="staged_shared_reduce",
        params=(
            LIRParam(
                "x",
                F64,
                shape=(tile_extent,),
                address_space=AddressSpace.GLOBAL,
                readonly=True,
            ),
            LIRParam(
                "weights",
                F64,
                shape=(tile_extent,),
                address_space=AddressSpace.CONSTANT,
            ),
            LIRParam(
                "y",
                F64,
                shape=(tile_extent,),
                address_space=AddressSpace.GLOBAL,
            ),
            LIRParam(
                "total",
                F64,
                shape=(1,),
                address_space=AddressSpace.GLOBAL,
            ),
            LIRParam(
                "peak_i32",
                I32,
                shape=(1,),
                address_space=AddressSpace.GLOBAL,
            ),
            LIRParam("n", I64),
        ),
        body=(
            LIRAlloc(
                "tile",
                F64,
                shape=(tile_extent,),
                address_space=AddressSpace.SHARED,
            ),
            LIRFor(
                var="i",
                start=0,
                stop=tile_extent,
                step=1,
                parallel=True,
                body=(
                    LIRLet(
                        "v",
                        LIRBinary(
                            "*",
                            LIRLoad("x", (i,), F64, AddressSpace.GLOBAL),
                            LIRLoad("weights", (i,), F64, AddressSpace.CONSTANT),
                            F64,
                        ),
                    ),
                    LIRStore(
                        "tile",
                        (i,),
                        LIRVar("v", F64),
                        AddressSpace.SHARED,
                    ),
                ),
            ),
            LIRBarrier(AddressSpace.SHARED),
            LIRFor(
                var="i",
                start=0,
                stop=tile_extent,
                step=1,
                parallel=True,
                body=(
                    LIRLet(
                        "tval",
                        LIRLoad("tile", (i,), F64, AddressSpace.SHARED),
                    ),
                    LIRStore(
                        "y",
                        (i,),
                        LIRVar("tval", F64),
                        AddressSpace.GLOBAL,
                    ),
                    LIRAtomic(
                        op="add",
                        buffer="total",
                        indices=(LIRConst(0, I64),),
                        value=LIRVar("tval", F64),
                        address_space=AddressSpace.GLOBAL,
                    ),
                    LIRAtomic(
                        op="max",
                        buffer="peak_i32",
                        indices=(LIRConst(0, I64),),
                        value=LIRConst(7, I32),
                        address_space=AddressSpace.GLOBAL,
                    ),
                ),
            ),
        ),
    )


def _make_f32_simd_axpy_kernel() -> LIRKernel:
    """Pure f32 LIR kernel with ``vector_lanes=4`` for WASM SIMD128 & FP32 GPU."""
    n = LIRVar("n", I64)
    i = LIRVar("i", I64)
    a = LIRVar("a", F32)
    return LIRKernel(
        name="axpy_f32",
        params=(
            LIRParam("x", F32, shape=(n,), readonly=True),
            LIRParam("y", F32, shape=(n,), readonly=True),
            LIRParam("out", F32, shape=(n,)),
            LIRParam("a", F32),
            LIRParam("n", I64),
        ),
        body=(
            LIRFor(
                var="i",
                start=0,
                stop=n,
                step=1,
                parallel=True,
                vector_lanes=4,
                body=(
                    LIRLet(
                        "scaled",
                        LIRBinary(
                            "*",
                            a,
                            LIRLoad("x", (i,), F32),
                            F32,
                        ),
                    ),
                    LIRStore(
                        "out",
                        (i,),
                        LIRBinary(
                            "+",
                            LIRVar("scaled", F32),
                            LIRLoad("y", (i,), F32),
                            F32,
                        ),
                    ),
                ),
            ),
        ),
    )


# ===========================================================================
# 1. End-to-End @kernel -> Term -> LIR -> Multi-Target Structural Tests
# ===========================================================================


class TestEndToEndMultiTargetEmission:
    @pytest.mark.parametrize(
        "kern",
        [_mt_stencil_1d, _mt_matvec, _mt_vec_sum, _mt_vec_max, _mt_relu],
        ids=["stencil_1d", "matvec", "vec_sum", "vec_max", "relu"],
    )
    def test_all_targets_emit_valid_source(self, kern: Any) -> None:
        lir = lower_term_to_lir(kern.term)
        assert verify_lir(lir) == []

        c_src = emit_for_target(lir, "c")
        cs_src = emit_for_target(lir, "c-source")
        ocl_src = emit_for_target(lir, "opencl")
        cuda_src = emit_for_target(lir, "cuda")
        wasm_c_src = emit_for_target(lir, "wasm")
        wasm_wat_src = emit_for_target(lir, "wasm", format="wat")

        assert c_src == cs_src
        assert f"void {kern.term.name}(" in c_src

        # OpenCL structural checks
        assert f"__kernel void {kern.term.name}(" in ocl_src
        assert "__global" in ocl_src
        assert "cl_khr_fp64" in ocl_src
        assert "#include" not in ocl_src

        # CUDA structural checks
        assert f'extern "C" __global__ void {kern.term.name}(' in cuda_src
        assert "__restrict__" in cuda_src

        # Freestanding WASM C structural checks (zero libc!)
        assert f'__attribute__((export_name("{kern.term.name}")))' in wasm_c_src
        assert "#include <stdio.h>" not in wasm_c_src
        assert "#include <stdlib.h>" not in wasm_c_src
        assert "#include <math.h>" not in wasm_c_src
        assert "#include <limits.h>" not in wasm_c_src

        # WASM WAT structural checks
        assert "(module" in wasm_wat_src
        assert f'(export "{kern.term.name}")' in wasm_wat_src
        assert '(memory (export "memory") 1)' in wasm_wat_src
        assert _parens_balanced(wasm_wat_src)

    def test_shared_memory_barrier_and_atomics_structural(self) -> None:
        for static_tile in (True, False):
            k = _make_shared_barrier_atomic_kernel(static_tile=static_tile)
            assert verify_lir(k) == []

            ocl = emit_opencl(k)
            assert "__kernel void staged_shared_reduce(" in ocl
            assert "__global" in ocl
            assert "__constant" in ocl
            assert "__local" in ocl
            assert "barrier(CLK_LOCAL_MEM_FENCE);" in ocl
            assert "get_global_id(0)" in ocl
            assert "cl_khr_fp64" in ocl
            assert "atomic_max(" in ocl
            assert "loopty_atomic_add_f64_global(" in ocl
            if static_tile:
                assert "__local double tile[64];" in ocl
            else:
                assert "__local double *restrict tile" in ocl

            cuda = emit_cuda(k)
            assert 'extern "C" __global__ void staged_shared_reduce(' in cuda
            assert "__shared__" in cuda
            assert "__syncthreads();" in cuda
            assert "blockIdx.x * blockDim.x + threadIdx.x" in cuda
            assert "atomicAdd(&total[0LL], tval);" in cuda
            assert "atomicMax(&peak_i32[0LL], 7);" in cuda
            if static_tile:
                assert "__shared__ double tile[64];" in cuda
            else:
                assert "extern __shared__ unsigned char __loopty_smem[];" in cuda

    def test_opencl_omits_fp64_pragma_for_pure_f32_kernel(self) -> None:
        k = _make_f32_simd_axpy_kernel()
        assert verify_lir(k) == []
        feat = analyze_kernel_features(k)
        assert feat.uses_f32 and not feat.uses_f64
        assert not feat.uses_shared_mem

        ocl = emit_opencl(k)
        assert "cl_khr_fp64" not in ocl
        assert "__kernel void axpy_f32(" in ocl
        assert "get_global_id(0)" in ocl

        ocl_seq = emit_opencl(k, map_parallel=False)
        assert "get_global_id" not in ocl_seq

        cuda_seq = emit_cuda(k, map_parallel=False)
        assert "blockIdx" not in cuda_seq

    def test_wasm_c_ast_driven_simd128_and_relu_bitselect(self) -> None:
        # 1) f32x4 AXPY -> wasm_f32x4_mul / wasm_f32x4_add / wasm_v128_load/store
        axpy = _make_f32_simd_axpy_kernel()
        src_axpy = emit_wasm_c(axpy, simd128=True)
        assert "#include <wasm_simd128.h>" in src_axpy
        assert "wasm_v128_load(" in src_axpy
        assert "wasm_v128_store(" in src_axpy
        assert "wasm_f32x4_splat(" in src_axpy
        assert "wasm_f32x4_mul(" in src_axpy
        assert "wasm_f32x4_add(" in src_axpy
        assert "#include <stdio.h>" not in src_axpy

        # With simd128=False, no SIMD intrinsics are emitted.
        src_scalar = emit_wasm_c(axpy, simd128=False)
        assert "wasm_simd128.h" not in src_scalar
        assert "wasm_v128_load" not in src_scalar

        # 2) f64x2 ReLU + sqrt -> wasm_f64x2_gt + wasm_v128_bitselect + wasm_f64x2_sqrt
        n = LIRVar("n", I64)
        i = LIRVar("i", I64)
        xi = LIRLoad("x", (i,), F64)
        relu_vec = LIRKernel(
            name="relu_sqrt_f64x2",
            params=(
                LIRParam("x", F64, shape=(n,), readonly=True),
                LIRParam("y", F64, shape=(n,)),
                LIRParam("n", I64),
            ),
            body=(
                LIRFor(
                    var="i",
                    start=0,
                    stop=n,
                    vector_lanes=2,
                    body=(
                        LIRStore(
                            "y",
                            (i,),
                            LIRSelect(
                                cond=LIRBinary(">", xi, LIRConst(0.0, F64), BOOL),
                                then_val=LIRCall("sqrt", (xi,), F64),
                                else_val=LIRConst(0.0, F64),
                                dtype=F64,
                            ),
                        ),
                    ),
                ),
            ),
        )
        assert verify_lir(relu_vec) == []
        src_relu = emit_wasm_c(relu_vec, simd128=True)
        assert "#include <wasm_simd128.h>" in src_relu
        assert "wasm_f64x2_gt(" in src_relu
        assert "wasm_f64x2_sqrt(" in src_relu
        assert "wasm_v128_bitselect(" in src_relu


# ===========================================================================
# 2. Live C99 and Live PyOpenCL Execution Parity Tests
# ===========================================================================


class TestLiveC99AndOpenCLParity:
    def test_c99_and_freestanding_wasm_c_compile_and_parity(
        self, tmp_path: Path
    ) -> None:
        rng = np.random.default_rng(101)
        x_np = rng.standard_normal(37).astype(np.float64)

        for target_name, stem_prefix in (("c", "c99"), ("wasm", "wasm_c")):
            # Stencil 1D
            lir_s = lower_term_to_lir(_mt_stencil_1d.term)
            src_s = emit_for_target(lir_s, target_name)
            lib_s = _compile_c_shared(src_s, tmp_path, f"{stem_prefix}_stencil")
            fn_s = lib_s._mt_stencil_1d
            fn_s.argtypes = [
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
                ctypes.c_int64,
            ]
            y_ref = Arr.zeros(x_np.size)
            _mt_stencil_1d(Arr.from_numpy(x_np.copy()), y_ref)
            y_out = np.full_like(x_np, -99.0)
            fn_s(
                x_np.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                y_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                x_np.size,
            )
            np.testing.assert_allclose(y_out, y_ref.numpy(), rtol=1e-14, atol=1e-14)

            # Matvec
            m_val, n_val = 7, 11
            A_np = np.ascontiguousarray(
                rng.standard_normal((m_val, n_val)), dtype=np.float64
            )
            vx_np = rng.standard_normal(n_val).astype(np.float64)
            lir_mv = lower_term_to_lir(_mt_matvec.term)
            lib_mv = _compile_c_shared(
                emit_for_target(lir_mv, target_name),
                tmp_path,
                f"{stem_prefix}_matvec",
            )
            fn_mv = lib_mv._mt_matvec
            fn_mv.argtypes = [
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
                ctypes.c_int64,
                ctypes.c_int64,
            ]
            mv_ref = Arr.zeros(m_val)
            _mt_matvec(
                Arr.from_numpy(A_np.copy()), Arr.from_numpy(vx_np.copy()), mv_ref
            )
            mv_out = np.zeros(m_val, dtype=np.float64)
            fn_mv(
                A_np.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                vx_np.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                mv_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                m_val,
                n_val,
            )
            np.testing.assert_allclose(mv_out, mv_ref.numpy(), rtol=1e-13, atol=1e-13)

            # Vector max reduction (tests -inf identity without <math.h> on wasm_c)
            lir_mx = lower_term_to_lir(_mt_vec_max.term)
            lib_mx = _compile_c_shared(
                emit_for_target(lir_mx, target_name),
                tmp_path,
                f"{stem_prefix}_vec_max",
            )
            fn_mx = lib_mx._mt_vec_max
            fn_mx.argtypes = [
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
                ctypes.c_int64,
            ]
            mx_ref = Arr.zeros(1)
            _mt_vec_max(Arr.from_numpy(x_np.copy()), mx_ref)
            mx_out = np.zeros(1, dtype=np.float64)
            fn_mx(
                x_np.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                mx_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                x_np.size,
            )
            np.testing.assert_allclose(mx_out, mx_ref.numpy(), rtol=1e-14, atol=1e-14)

        # Also compile SIMD128-annotated AXPY f32 freestanding C99 on host C compiler.
        axpy_src = emit_wasm_c(_make_f32_simd_axpy_kernel(), simd128=True)
        lib_axpy = _compile_c_shared(axpy_src, tmp_path, "wasm_c_axpy_f32")
        fn_axpy = lib_axpy.axpy_f32
        fn_axpy.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.c_int64,
        ]
        xf = rng.standard_normal(19).astype(np.float32)
        yf = rng.standard_normal(19).astype(np.float32)
        of = np.zeros_like(xf)
        fn_axpy(
            xf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            yf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            of.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_float(2.5),
            xf.size,
        )
        np.testing.assert_allclose(of, np.float32(2.5) * xf + yf, rtol=1e-6, atol=1e-6)

    def test_opencl_live_parity_lowered_kernels(self) -> None:
        cl, ctx, queue = _get_opencl_ctx_queue(require_fp64=True)
        mf = cl.mem_flags
        rng = np.random.default_rng(2026)

        # 1) 1D stencil
        x_np = rng.standard_normal(41).astype(np.float64)
        y_ref = Arr.zeros(x_np.size)
        _mt_stencil_1d(Arr.from_numpy(x_np.copy()), y_ref)

        ocl_stencil = emit_for_target(lower_term_to_lir(_mt_stencil_1d.term), "opencl")
        prg = cl.Program(ctx, ocl_stencil).build()
        x_buf = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=x_np)
        y_buf = cl.Buffer(ctx, mf.WRITE_ONLY, x_np.nbytes)
        prg._mt_stencil_1d(queue, (1,), None, x_buf, y_buf, np.int64(x_np.size))
        y_ocl = np.empty_like(x_np)
        cl.enqueue_copy(queue, y_ocl, y_buf).wait()
        np.testing.assert_allclose(y_ocl, y_ref.numpy(), rtol=1e-13, atol=1e-13)

        # 2) Matvec
        m_val, n_val = 8, 12
        A_np = np.ascontiguousarray(
            rng.standard_normal((m_val, n_val)), dtype=np.float64
        )
        vx_np = rng.standard_normal(n_val).astype(np.float64)
        mv_ref = Arr.zeros(m_val)
        _mt_matvec(Arr.from_numpy(A_np.copy()), Arr.from_numpy(vx_np.copy()), mv_ref)

        ocl_mv = emit_for_target(lower_term_to_lir(_mt_matvec.term), "opencl")
        prg_mv = cl.Program(ctx, ocl_mv).build()
        A_buf = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=A_np)
        vx_buf = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=vx_np)
        mv_buf = cl.Buffer(ctx, mf.WRITE_ONLY, m_val * 8)
        prg_mv._mt_matvec(
            queue, (1,), None, A_buf, vx_buf, mv_buf, np.int64(m_val), np.int64(n_val)
        )
        mv_ocl = np.empty(m_val, dtype=np.float64)
        cl.enqueue_copy(queue, mv_ocl, mv_buf).wait()
        np.testing.assert_allclose(mv_ocl, mv_ref.numpy(), rtol=1e-13, atol=1e-13)

        # 3) vec_sum + vec_max + relu
        for kern in (_mt_vec_sum, _mt_vec_max):
            ref = Arr.zeros(1)
            kern(Arr.from_numpy(x_np.copy()), ref)
            src = emit_for_target(lower_term_to_lir(kern.term), "opencl")
            p = cl.Program(ctx, src).build()
            out_buf = cl.Buffer(ctx, mf.WRITE_ONLY, 8)
            getattr(p, kern.term.name)(
                queue, (1,), None, x_buf, out_buf, np.int64(x_np.size)
            )
            out_ocl = np.empty(1, dtype=np.float64)
            cl.enqueue_copy(queue, out_ocl, out_buf).wait()
            np.testing.assert_allclose(out_ocl, ref.numpy(), rtol=1e-13, atol=1e-13)

        relu_ref = Arr.zeros(x_np.size)
        _mt_relu(Arr.from_numpy(x_np.copy()), relu_ref)
        p_relu = cl.Program(
            ctx, emit_for_target(lower_term_to_lir(_mt_relu.term), "opencl")
        ).build()
        p_relu._mt_relu(queue, (1,), None, x_buf, y_buf, np.int64(x_np.size))
        relu_ocl = np.empty_like(x_np)
        cl.enqueue_copy(queue, relu_ocl, y_buf).wait()
        np.testing.assert_allclose(relu_ocl, relu_ref.numpy(), rtol=1e-14, atol=1e-14)

    def test_opencl_live_parallel_shared_memory_barrier_parity(self) -> None:
        cl, ctx, queue = _get_opencl_ctx_queue(require_fp64=True)
        mf = cl.mem_flags

        # Cross-work-item shift through __local memory + barrier(CLK_LOCAL_MEM_FENCE)
        # proves genuine parallel work-item mapping and barrier synchronization.
        n_items = 64
        i = LIRVar("i", I64)
        shift_kernel = LIRKernel(
            name="local_ring_shift",
            params=(
                LIRParam("x", F64, shape=(n_items,), readonly=True),
                LIRParam("y", F64, shape=(n_items,)),
            ),
            body=(
                LIRAlloc(
                    "tile",
                    F64,
                    shape=(n_items,),
                    address_space=AddressSpace.SHARED,
                ),
                LIRFor(
                    var="i",
                    start=0,
                    stop=n_items,
                    parallel=True,
                    body=(
                        LIRStore(
                            "tile",
                            (i,),
                            LIRBinary(
                                "+",
                                LIRLoad("x", (i,), F64, AddressSpace.GLOBAL),
                                LIRConst(1.0, F64),
                                F64,
                            ),
                            AddressSpace.SHARED,
                        ),
                    ),
                ),
                LIRBarrier(AddressSpace.SHARED),
                LIRFor(
                    var="i",
                    start=0,
                    stop=n_items,
                    parallel=True,
                    body=(
                        LIRLet(
                            "nbr",
                            LIRBinary(
                                "%",
                                LIRBinary("+", i, LIRConst(1, I64), I64),
                                LIRConst(n_items, I64),
                                I64,
                            ),
                        ),
                        LIRStore(
                            "y",
                            (i,),
                            LIRLoad(
                                "tile",
                                (LIRVar("nbr", I64),),
                                F64,
                                AddressSpace.SHARED,
                            ),
                            AddressSpace.GLOBAL,
                        ),
                    ),
                ),
            ),
        )
        ocl_src = emit_for_target(shift_kernel, "opencl")
        assert "__local double tile[64];" in ocl_src
        assert "barrier(CLK_LOCAL_MEM_FENCE);" in ocl_src
        assert "get_global_id(0)" in ocl_src

        prg = cl.Program(ctx, ocl_src).build()
        x_np = np.arange(n_items, dtype=np.float64) * 0.5
        x_buf = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=x_np)
        y_buf = cl.Buffer(ctx, mf.WRITE_ONLY, x_np.nbytes)
        prg.local_ring_shift(queue, (n_items,), (n_items,), x_buf, y_buf)
        y_ocl = np.empty_like(x_np)
        cl.enqueue_copy(queue, y_ocl, y_buf).wait()

        expected = np.roll(x_np + 1.0, -1)
        np.testing.assert_allclose(y_ocl, expected, rtol=1e-14, atol=1e-14)

    def test_opencl_live_f32_parallel_axpy(self) -> None:
        cl, ctx, queue = _get_opencl_ctx_queue(require_fp64=False)
        mf = cl.mem_flags
        k = _make_f32_simd_axpy_kernel()
        ocl_src = emit_for_target(k, "opencl")
        assert "cl_khr_fp64" not in ocl_src

        prg = cl.Program(ctx, ocl_src).build()
        rng = np.random.default_rng(9)
        n_val = 128
        x_np = rng.standard_normal(n_val).astype(np.float32)
        y_np = rng.standard_normal(n_val).astype(np.float32)
        x_buf = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=x_np)
        y_buf = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=y_np)
        out_buf = cl.Buffer(ctx, mf.WRITE_ONLY, x_np.nbytes)
        prg.axpy_f32(
            queue,
            (32,),  # intentionally smaller than n_val to exercise grid-stride loop
            None,
            x_buf,
            y_buf,
            out_buf,
            np.float32(3.25),
            np.int64(n_val),
        )
        out_ocl = np.empty_like(x_np)
        cl.enqueue_copy(queue, out_ocl, out_buf).wait()
        np.testing.assert_allclose(
            out_ocl, np.float32(3.25) * x_np + y_np, rtol=1e-6, atol=1e-6
        )


# ===========================================================================
# 3. Verification Gate, Capability Refusals & BackendRegistry Integration
# ===========================================================================


class TestVerificationCapabilitiesAndRegistry:
    def test_all_emitters_enforce_verify_lir_gate(self) -> None:
        bad_kernel = LIRKernel(
            name="bad_divergent",
            params=(
                LIRParam("x", F64, shape=(LIRVar("n", I64),), readonly=True),
                LIRParam("n", I64),
            ),
            body=(
                LIRFor(
                    var="i",
                    start=0,
                    stop=LIRVar("n", I64),
                    body=(
                        LIRIf(
                            cond=LIRBinary(
                                ">",
                                LIRLoad("x", (LIRVar("i", I64),), F64),
                                LIRConst(0.0, F64),
                                BOOL,
                            ),
                            uniform=False,
                            then_body=(LIRBarrier(AddressSpace.SHARED),),
                        ),
                    ),
                ),
            ),
        )

        for emitter in (
            emit_opencl,
            emit_cuda,
            emit_wasm_c,
            emit_wasm_wat,
            lambda k: emit_for_target(k, "opencl"),
            lambda k: emit_for_target(k, "c"),
        ):
            with pytest.raises(LIRVerificationError, match="divergent") as exc_info:
                emitter(bad_kernel)
            assert exc_info.value.kernel_name == "bad_divergent"
            assert len(exc_info.value.errors) >= 1

    def test_capability_refusal_supports_fp64_false(self) -> None:
        f64_kernel = lower_term_to_lir(_mt_stencil_1d.term)
        f32_kernel = _make_f32_simd_axpy_kernel()

        fp32_only_gpu = TargetCaps(
            name="opencl",
            kind="gpu",
            host_callable=False,
            requires_queue=True,
            address_spaces=OPENCL_CAPS.address_spaces,
            supports_shared_mem=True,
            supports_subgroups=True,
            supports_simd=True,
            simd_widths=(2, 4),
            supports_relaxed_simd=False,
            supports_fp64=False,
            supports_fp16=True,
            supports_bf16=False,
            supports_tensor_cores=False,
            supports_openmp=False,
            supports_mpi=False,
            c_flags_applicable=False,
            needs_constant_local_bounds=True,
        )

        reasons = validate_target_compatibility(f64_kernel, fp32_only_gpu)
        assert any("supports_fp64=False" in r for r in reasons)

        with pytest.raises(LIRCapabilityError, match="supports_fp64=False"):
            emit_for_target(f64_kernel, "opencl", caps=fp32_only_gpu)

        # Pure f32 kernel is accepted by the same fp32-only TargetCaps.
        src = emit_for_target(f32_kernel, "opencl", caps=fp32_only_gpu)
        assert "__kernel void axpy_f32(" in src
        assert "cl_khr_fp64" not in src

        # Also works when registered as a custom target in an isolated BackendRegistry.
        metal_caps = TargetCaps(
            name="metal",
            kind="gpu",
            host_callable=False,
            requires_queue=False,
            address_spaces=frozenset({"global", "threadgroup", "private"}),
            supports_shared_mem=True,
            supports_subgroups=True,
            supports_simd=True,
            simd_widths=(2, 4),
            supports_relaxed_simd=False,
            supports_fp64=False,
            supports_fp16=True,
            supports_bf16=True,
            supports_tensor_cores=True,
            supports_openmp=False,
            supports_mpi=False,
            c_flags_applicable=False,
            needs_constant_local_bounds=True,
        )
        reg = BackendRegistry(load_builtins=True, entry_point_group=None)
        reg.register(metal_caps)
        with pytest.raises(LIRCapabilityError, match="supports_fp64=False"):
            emit_for_target(f64_kernel, "metal", registry=reg)

    def test_capability_refusal_supports_shared_mem_false(self) -> None:
        shared_kernel = _make_shared_barrier_atomic_kernel(static_tile=True)

        for target_name in ("c", "c-source", "wasm", "wasm32", "wasm_simd128"):
            with pytest.raises(
                LIRCapabilityError, match="supports_shared_mem=False"
            ):
                emit_for_target(shared_kernel, target_name)

        with pytest.raises(LIRCapabilityError, match="SHARED"):
            emit_wasm_wat(shared_kernel)

        # Targets with supports_shared_mem=True accept it cleanly.
        assert "__local" in emit_for_target(shared_kernel, "opencl")
        assert "__shared__" in emit_for_target(shared_kernel, "cuda:sm_90a")

    def test_aliases_parameterized_specs_and_lir_target_adapter(self) -> None:
        lir = lower_term_to_lir(_mt_relu.term)

        # Target aliases and parameterized specs flow through BackendRegistry.
        assert emit_target is emit_for_target
        assert 'extern "C" __global__' in emit_target(lir, "CUDA")
        assert 'extern "C" __global__' in emit_target(lir, "cuda:sm_90a")
        assert "export_name" in emit_target(lir, "wasm32")
        assert "export_name" in emit_target(lir, "wasm_simd128")
        assert "export_name" in emit_target(lir, "wasm_relaxed_simd")

        # LIRTargetAdapter satisfies Backend protocol and registers cleanly.
        reg = BackendRegistry(load_builtins=False, entry_point_group=None)
        for name in ("c", "opencl", "cuda", "wasm"):
            adapter = LIRTargetAdapter(name)
            assert isinstance(adapter, Backend)
            assert adapter.name == name
            ok, reason = adapter.is_available()
            assert ok is True and name in reason
            reg.register(adapter)

        assert reg.names() == ("c", "cuda", "opencl", "wasm")

        # compile_schedule accepts both LIRKernel and @kernel objects directly.
        ocl_backend = reg.get("opencl")
        src_from_lir = ocl_backend.compile_schedule(lir)
        src_from_kernel = ocl_backend.compile_schedule(_mt_relu)
        assert src_from_lir == src_from_kernel
        assert "__kernel void _mt_relu(" in src_from_kernel

        cuda_backend = reg.get("cuda:sm_80")
        assert '__global__ void _mt_relu(' in cuda_backend.compile_schedule(_mt_relu)


# ===========================================================================
# 4. Strict Zero-loopy / Zero-islpy / Zero-regex Isolation Guards
# ===========================================================================


class TestZeroLoopyZeroRegexIsolation:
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

    def test_static_ast_has_zero_loopy_islpy_and_re(self) -> None:
        emitters_dir = REPO_SRC / "loopty" / "backends" / "lir_emitters"
        emitters_files = sorted(emitters_dir.rglob("*.py"))
        assert emitters_files, "Expected lir_emitters package files"
        for path in emitters_files:
            imported = self._ast_imported_roots(path)
            rel = path.relative_to(REPO_SRC)
            assert "loopy" not in imported, f"Unexpected loopy import in {rel}"
            assert "islpy" not in imported, f"Unexpected islpy import in {rel}"
            assert "re" not in imported, f"Unexpected re import in {rel}"

    def test_subprocess_emission_imports_zero_loopy_and_zero_islpy(self) -> None:
        env = dict(os.environ)
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = (
            f"{REPO_SRC}{os.pathsep}{existing_pp}" if existing_pp else str(REPO_SRC)
        )
        script = (
            "import sys\n"
            "from loopty.ir.lir import (\n"
            "    F32, F64, I64, AddressSpace, LIRAlloc, LIRBarrier, LIRBinary,\n"
            "    LIRConst, LIRFor, LIRKernel, LIRLoad, LIRParam, LIRStore, LIRVar,\n"
            ")\n"
            "from loopty.backends.lir_emitters import (\n"
            "    LIRTargetAdapter, emit_cuda, emit_for_target, emit_opencl,\n"
            "    emit_wasm_c, emit_wasm_wat,\n"
            ")\n"
            "n = LIRVar('n', I64)\n"
            "i = LIRVar('i', I64)\n"
            "k = LIRKernel(\n"
            "    name='scale',\n"
            "    params=(\n"
            "        LIRParam('x', F32, shape=(n,), readonly=True),\n"
            "        LIRParam('y', F32, shape=(n,)),\n"
            "        LIRParam('n', I64),\n"
            "    ),\n"
            "    body=(\n"
            "        LIRFor(\n"
            "            var='i', start=0, stop=n, parallel=True, vector_lanes=4,\n"
            "            body=(\n"
            "                LIRStore(\n"
            "                    'y', (i,),\n"
            "                    LIRBinary(\n"
            "                        '*', LIRLoad('x', (i,), F32),\n"
            "                        LIRConst(2.0, F32), F32,\n"
            "                    ),\n"
            "                ),\n"
            "            ),\n"
            "        ),\n"
            "    ),\n"
            ")\n"
            "assert '__kernel void scale(' in emit_opencl(k)\n"
            "assert '__global__ void scale(' in emit_cuda(k)\n"
            "assert 'wasm_f32x4_mul' in emit_wasm_c(k)\n"
            "assert '(module' in emit_wasm_wat(k)\n"
            "assert 'void scale(' in emit_for_target(k, 'c')\n"
            "adapter = LIRTargetAdapter('opencl')\n"
            "assert '__kernel void scale(' in adapter.compile_schedule(k)\n"
            "bad = [m for m in ('loopy', 'islpy', 'pyopencl') if m in sys.modules]\n"
            "assert not bad, f'unexpected imports: {bad}'\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, (
            f"subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )


def test_sort_to_lir_type_numpy_scalar_types() -> None:
    """NumPy scalar classes like np.float32 must not recurse on numpy.generic.base."""
    from loopty.ir.lir import C64, C128, F32, F64, I32, I64
    from loopty.ir.lir_frontend.types import _sort_to_lir_type

    assert _sort_to_lir_type(np.float32) == F32
    assert _sort_to_lir_type(np.float64) == F64
    assert _sort_to_lir_type(np.int32) == I32
    assert _sort_to_lir_type(np.int64) == I64
    assert _sort_to_lir_type(np.complex64) == C64
    assert _sort_to_lir_type(np.complex128) == C128
    assert _sort_to_lir_type(np.dtype("float32")) == F32
    assert _sort_to_lir_type(np.dtype("float64")) == F64
