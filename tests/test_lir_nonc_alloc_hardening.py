# SPDX-License-Identifier: MIT
"""Hardening tests for LIRAlloc bounds and dynamic-extent handling in non-C emitters.

Covers ``emit_cuda``, ``emit_opencl``, and ``emit_wasm_c`` (both direct calls
and ``emit_for_target`` dispatch):

1. Compile-time-constant ``PRIVATE`` ``LIRAlloc`` buffers within target bounds
   emit valid fixed-size arrays (including 2D shapes, initializers, and complex
   buffers) and never emit C99 VLA declarations.
2. Static and dynamic ``AddressSpace.SHARED`` ``LIRAlloc`` buffers continue to
   emit valid CUDA ``__shared__`` / dynamic ``__loopty_smem`` and OpenCL
   ``__local`` / dynamic ``__local`` kernel parameters.
3. Dynamic-extent, oversized static, cumulative-overflow, non-positive-extent,
   and ``GLOBAL`` buffer ``LIRAlloc`` nodes raise actionable
   :class:`LIRCapabilityError` in ``cuda``, ``opencl``, and ``wasm_c``.
4. Emitted freestanding ``wasm_c`` compiles cleanly under ``-Wvla -Werror``
   with both ``clang --target=wasm32`` (when installed) and the host C compiler,
   and executes with exact numerical parity.
"""

from __future__ import annotations

import ctypes
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from loopty.backends.lir_emitters import (
    GPU_PRIVATE_STACK_LIMIT_BYTES,
    WASM_STACK_ALLOC_CUMULATIVE_LIMIT_BYTES,
    WASM_STACK_ALLOC_LIMIT_BYTES,
    LIRCapabilityError,
    emit_cuda,
    emit_for_target,
    emit_opencl,
    emit_wasm_c,
)
from loopty.ir.lir import (
    BOOL,
    C128,
    F64,
    I64,
    AddressSpace,
    LIRAffineRegion,
    LIRAlloc,
    LIRBarrier,
    LIRBinary,
    LIRConst,
    LIRFor,
    LIRIf,
    LIRKernel,
    LIRLoad,
    LIRParam,
    LIRStore,
    LIRType,
    LIRVar,
    LIRWhile,
    verify_lir,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_kernel_with_allocs(
    allocs: tuple[LIRAlloc, ...],
    *,
    name: str = "alloc_test",
    extra_body: tuple[object, ...] = (),
) -> LIRKernel:
    n = LIRVar("n", I64)
    k = LIRKernel(
        name=name,
        params=(
            LIRParam("x", F64, shape=(n,), readonly=True),
            LIRParam("y", F64, shape=(n,)),
            LIRParam("n", I64),
        ),
        body=(*allocs, *extra_body),  # type: ignore[arg-type]
    )
    assert verify_lir(k) == []
    return k


def _make_static_private_roundtrip_kernel(
    *,
    extent: int = 32,
    dtype: LIRType = F64,
    shape: tuple[int, ...] | None = None,
    with_init: bool = True,
    name: str = "private_roundtrip",
) -> LIRKernel:
    dims = shape if shape is not None else (extent,)
    total = 1
    for d in dims:
        total *= d
    i = LIRVar("i", I64)
    if dtype.is_complex:
        init_expr = LIRConst(complex(1.5, -0.5), dtype) if with_init else None
    else:
        init_expr = LIRConst(2.0, dtype) if with_init else None

    if len(dims) == 1:
        idx_tuple = (i,)
    else:
        cols = LIRConst(dims[1], I64)
        idx_tuple = (
            LIRBinary("//", i, cols, I64),
            LIRBinary("%", i, cols, I64),
        )

    k = LIRKernel(
        name=name,
        params=(
            LIRParam("x", dtype, shape=(total,), readonly=True),
            LIRParam("y", dtype, shape=(total,)),
        ),
        body=(
            LIRAlloc(
                "tmp",
                dtype,
                shape=dims,
                address_space=AddressSpace.PRIVATE,
                init=init_expr,
            ),
            LIRFor(
                var="i",
                start=0,
                stop=total,
                body=(
                    LIRStore(
                        "tmp",
                        idx_tuple,
                        LIRBinary(
                            "+",
                            LIRLoad("tmp", idx_tuple, dtype, AddressSpace.PRIVATE),
                            LIRLoad("x", (i,), dtype, AddressSpace.GLOBAL),
                            dtype,
                        ),
                        AddressSpace.PRIVATE,
                    ),
                ),
            ),
            LIRFor(
                var="i",
                start=0,
                stop=total,
                body=(
                    LIRStore(
                        "y",
                        (i,),
                        LIRLoad("tmp", idx_tuple, dtype, AddressSpace.PRIVATE),
                        AddressSpace.GLOBAL,
                    ),
                ),
            ),
        ),
    )
    assert verify_lir(k) == []
    return k


def _make_shared_kernel(*, dynamic: bool, multi: bool = False) -> LIRKernel:
    n = LIRVar("n", I64)
    i = LIRVar("i", I64)
    ext = n if dynamic else LIRConst(64, I64)
    allocs: list[LIRAlloc] = [
        LIRAlloc(
            "tile_a",
            F64,
            shape=(ext,),
            address_space=AddressSpace.SHARED,
            init=LIRConst(0.0, F64),
        )
    ]
    if multi:
        allocs.append(
            LIRAlloc(
                "tile_b",
                F64,
                shape=(ext,),
                address_space=AddressSpace.SHARED,
            )
        )
    k = LIRKernel(
        name="shared_tile_kernel",
        params=(
            LIRParam("x", F64, shape=(ext,), readonly=True),
            LIRParam("y", F64, shape=(ext,)),
            LIRParam("n", I64),
        ),
        body=(
            *allocs,
            LIRFor(
                var="i",
                start=0,
                stop=ext,
                parallel=True,
                body=(
                    LIRStore(
                        "tile_a",
                        (i,),
                        LIRLoad("x", (i,), F64, AddressSpace.GLOBAL),
                        AddressSpace.SHARED,
                    ),
                ),
            ),
            LIRBarrier(AddressSpace.SHARED),
            LIRFor(
                var="i",
                start=0,
                stop=ext,
                parallel=True,
                body=(
                    LIRStore(
                        "y",
                        (i,),
                        LIRLoad("tile_a", (i,), F64, AddressSpace.SHARED),
                        AddressSpace.GLOBAL,
                    ),
                ),
            ),
        ),
    )
    assert verify_lir(k) == []
    return k


def _find_c_compiler() -> str | None:
    for candidate in ("cc", "gcc", "clang"):
        found = shutil.which(candidate)
        if found is not None:
            return found
    return None


# ===========================================================================
# 1. Valid compile-time-constant PRIVATE allocations across all 3 emitters
# ===========================================================================


class TestStaticPrivateAllocEmission:
    def test_small_1d_and_2d_static_private_arrays(self) -> None:
        k1 = _make_static_private_roundtrip_kernel(extent=64, with_init=True)
        k2 = _make_static_private_roundtrip_kernel(shape=(8, 4), with_init=True)

        cuda_1 = emit_cuda(k1)
        ocl_1 = emit_opencl(k1)
        wasm_1 = emit_wasm_c(k1)

        assert "double tmp[64];" in cuda_1
        assert "double tmp[64];" in ocl_1
        assert "double tmp[64];" in wasm_1
        assert "__init_tmp < (64LL)" in cuda_1
        assert "__init_tmp < (64L)" in ocl_1
        assert "__init_tmp < (64LL)" in wasm_1

        cuda_2 = emit_cuda(k2)
        ocl_2 = emit_opencl(k2)
        wasm_2 = emit_wasm_c(k2)

        assert "double tmp[32];" in cuda_2
        assert "double tmp[32];" in ocl_2
        assert "double tmp[32];" in wasm_2

    def test_complex128_static_private_array_uses_exact_component_count(self) -> None:
        kc = _make_static_private_roundtrip_kernel(
            extent=16, dtype=C128, with_init=True, name="c128_private"
        )
        for src in (emit_cuda(kc), emit_opencl(kc), emit_wasm_c(kc)):
            assert "double tmp[32];" in src

    def test_exact_limit_boundary_accepted(self) -> None:
        gpu_max_f64 = GPU_PRIVATE_STACK_LIMIT_BYTES // 8
        k_gpu_max = _make_kernel_with_allocs(
            (LIRAlloc("buf", F64, shape=(gpu_max_f64,)),)
        )
        assert f"double buf[{gpu_max_f64}];" in emit_cuda(k_gpu_max)
        assert f"double buf[{gpu_max_f64}];" in emit_opencl(k_gpu_max)

        # Two half-limit buffers fit exactly inside the GPU private budget.
        gpu_half_f64 = gpu_max_f64 // 2
        k_gpu_two = _make_kernel_with_allocs(
            (
                LIRAlloc("a", F64, shape=(gpu_half_f64,)),
                LIRAlloc("b", F64, shape=(gpu_half_f64,)),
            )
        )
        assert f"double a[{gpu_half_f64}];" in emit_cuda(k_gpu_two)
        assert f"double b[{gpu_half_f64}];" in emit_opencl(k_gpu_two)

        # Exact single-buffer and cumulative boundaries for freestanding WASM C.
        wasm_max_f64 = WASM_STACK_ALLOC_LIMIT_BYTES // 8
        k_wasm_max = _make_kernel_with_allocs(
            (LIRAlloc("buf", F64, shape=(wasm_max_f64,)),)
        )
        assert f"double buf[{wasm_max_f64}];" in emit_wasm_c(k_wasm_max)

        num_chunks = (
            WASM_STACK_ALLOC_CUMULATIVE_LIMIT_BYTES // WASM_STACK_ALLOC_LIMIT_BYTES
        )
        k_wasm_cum = _make_kernel_with_allocs(
            tuple(
                LIRAlloc(f"b{idx}", F64, shape=(wasm_max_f64,))
                for idx in range(num_chunks)
            )
        )
        wasm_src = emit_wasm_c(k_wasm_cum)
        for idx in range(num_chunks):
            assert f"double b{idx}[{wasm_max_f64}];" in wasm_src

    def test_scalar_private_allocs_unaffected(self) -> None:
        k = _make_kernel_with_allocs(
            (
                LIRAlloc("acc", F64, shape=(), init=LIRConst(0.0, F64)),
                LIRAlloc("z", C128, shape=(), init=LIRConst(1.0 + 2.0j, C128)),
            )
        )
        for src in (emit_cuda(k), emit_opencl(k), emit_wasm_c(k)):
            assert "double acc = 0.0;" in src
            assert "double z_re = 1.0;" in src
            assert "double z_im = 2.0;" in src


# ===========================================================================
# 2. Dynamic & Static SHARED memory preservation in CUDA & OpenCL
# ===========================================================================


class TestGPUSharedAllocPreserved:
    def test_static_and_dynamic_shared_cuda_and_opencl(self) -> None:
        k_static = _make_shared_kernel(dynamic=False)
        assert "__shared__ double tile_a[64];" in emit_cuda(k_static)
        assert "__local double tile_a[64];" in emit_opencl(k_static)

        k_dyn = _make_shared_kernel(dynamic=True, multi=True)
        cuda_dyn = emit_cuda(k_dyn)
        assert "extern __shared__ unsigned char __loopty_smem[];" in cuda_dyn
        assert "double *tile_a = (double *)__loopty_smem;" in cuda_dyn
        assert "double *tile_b = (double *)(__loopty_smem +" in cuda_dyn

        ocl_dyn = emit_opencl(k_dyn)
        assert "__local double *restrict tile_a" in ocl_dyn
        assert "__local double *restrict tile_b" in ocl_dyn

    @pytest.mark.parametrize("bad_dim", [0, -8])
    def test_nonpositive_static_shared_rejected(self, bad_dim: int) -> None:
        k = _make_kernel_with_allocs(
            (
                LIRAlloc(
                    "bad_smem",
                    F64,
                    shape=(LIRConst(bad_dim, I64),),
                    address_space=AddressSpace.SHARED,
                ),
            )
        )
        for target, emitter in (("cuda", emit_cuda), ("opencl", emit_opencl)):
            with pytest.raises(LIRCapabilityError, match="non-positive") as exc_info:
                emitter(k)
            assert exc_info.value.target == target


# ===========================================================================
# 3. GPU PRIVATE hardening (CUDA & OpenCL): zero VLAs, crisp errors
# ===========================================================================


class TestGPUPrivateAllocHardening:
    @pytest.mark.parametrize("target", ["cuda", "opencl"])
    def test_dynamic_private_alloc_raises_capability_error(self, target: str) -> None:
        n = LIRVar("n", I64)
        k = _make_kernel_with_allocs(
            (LIRAlloc("scratch", F64, shape=(n,), address_space=AddressSpace.PRIVATE),),
            name="dyn_priv_1d",
        )
        emitter = emit_cuda if target == "cuda" else emit_opencl

        for fn in (emitter, lambda knl: emit_for_target(knl, target)):
            with pytest.raises(LIRCapabilityError) as exc_info:
                fn(k)
            err = exc_info.value
            assert err.kernel_name == "dyn_priv_1d"
            assert err.target == target
            msg = str(err)
            assert "scratch" in msg
            assert "dynamic" in msg
            assert "Const[...]" in msg
            assert "AddressSpace.SHARED" in msg

    @pytest.mark.parametrize("target", ["cuda", "opencl"])
    def test_mixed_2d_and_complex_dynamic_private_rejected(self, target: str) -> None:
        n = LIRVar("n", I64)
        k_2d = _make_kernel_with_allocs(
            (LIRAlloc("tile2d", F64, shape=(LIRConst(8, I64), n)),)
        )
        k_cpx = _make_kernel_with_allocs((LIRAlloc("zbuf", C128, shape=(n,)),))
        for k in (k_2d, k_cpx):
            with pytest.raises(LIRCapabilityError, match="dynamic"):
                emit_for_target(k, target)

    @pytest.mark.parametrize("target", ["cuda", "opencl"])
    def test_nested_dynamic_private_alloc_rejected(self, target: str) -> None:
        n = LIRVar("n", I64)
        nested_alloc = LIRAlloc("inner_tmp", F64, shape=(n,))
        cases = (
            LIRFor("i", 0, n, body=(nested_alloc,)),
            LIRIf(
                LIRBinary(">", n, LIRConst(0, I64), BOOL),
                then_body=(nested_alloc,),
            ),
            LIRWhile(
                LIRBinary(">", n, LIRConst(0, I64), BOOL),
                body=(nested_alloc,),
                max_iters=LIRConst(1, I64),
            ),
            LIRAffineRegion("r0", body=(nested_alloc,)),
        )
        for stmt in cases:
            k = _make_kernel_with_allocs((), extra_body=(stmt,))
            with pytest.raises(LIRCapabilityError, match="inner_tmp"):
                emit_for_target(k, target)

    @pytest.mark.parametrize("target", ["cuda", "opencl"])
    def test_oversized_and_cumulative_static_private_rejected(
        self, target: str
    ) -> None:
        over_f64 = GPU_PRIVATE_STACK_LIMIT_BYTES // 8 + 1
        k_single = _make_kernel_with_allocs((LIRAlloc("big", F64, shape=(over_f64,)),))
        with pytest.raises(LIRCapabilityError, match="private stack limit"):
            emit_for_target(k_single, target)

        # Complex128 is 16 bytes/element -> half as many elements exceed 16 KiB.
        over_c128 = GPU_PRIVATE_STACK_LIMIT_BYTES // 16 + 1
        k_cpx = _make_kernel_with_allocs((LIRAlloc("big_z", C128, shape=(over_c128,)),))
        with pytest.raises(LIRCapabilityError, match="private stack limit"):
            emit_for_target(k_cpx, target)

        # Cumulative overflow: two buffers each <= limit whose sum > limit.
        chunk_f64 = (GPU_PRIVATE_STACK_LIMIT_BYTES // 8) * 3 // 4
        k_cum = _make_kernel_with_allocs(
            (
                LIRAlloc("b0", F64, shape=(chunk_f64,)),
                LIRAlloc("b1", F64, shape=(chunk_f64,)),
            )
        )
        with pytest.raises(LIRCapabilityError, match="cumulative PRIVATE"):
            emit_for_target(k_cum, target)

    @pytest.mark.parametrize("target", ["cuda", "opencl"])
    @pytest.mark.parametrize("bad_dim", [0, -4])
    def test_nonpositive_private_extent_rejected(
        self, target: str, bad_dim: int
    ) -> None:
        k = _make_kernel_with_allocs(
            (LIRAlloc("bad", F64, shape=(LIRConst(bad_dim, I64),)),)
        )
        with pytest.raises(LIRCapabilityError, match="non-positive"):
            emit_for_target(k, target)

    @pytest.mark.parametrize("target", ["cuda", "opencl"])
    def test_global_buffer_alloc_rejected(self, target: str) -> None:
        k = _make_kernel_with_allocs(
            (
                LIRAlloc(
                    "gbuf",
                    F64,
                    shape=(LIRConst(16, I64),),
                    address_space=AddressSpace.GLOBAL,
                ),
            )
        )
        with pytest.raises(LIRCapabilityError, match="GLOBAL address space"):
            emit_for_target(k, target)


# ===========================================================================
# 4. Freestanding WASM C hardening: zero VLAs, bounded stack, crisp errors
# ===========================================================================


class TestWasmCAllocHardening:
    def test_dynamic_alloc_raises_capability_error(self) -> None:
        n = LIRVar("n", I64)
        k = _make_kernel_with_allocs(
            (LIRAlloc("wbuf", F64, shape=(n,)),),
            name="wasm_dyn_alloc",
        )
        for fn in (emit_wasm_c, lambda knl: emit_for_target(knl, "wasm")):
            with pytest.raises(LIRCapabilityError) as exc_info:
                fn(k)
            err = exc_info.value
            assert err.kernel_name == "wasm_dyn_alloc"
            assert err.target == "wasm"
            msg = str(err)
            assert "wbuf" in msg
            assert "dynamic" in msg
            assert "arena_plan()" in msg

    def test_mixed_2d_complex_and_nested_dynamic_rejected(self) -> None:
        n = LIRVar("n", I64)
        k_2d = _make_kernel_with_allocs(
            (LIRAlloc("w2d", F64, shape=(LIRConst(4, I64), n)),)
        )
        k_cpx = _make_kernel_with_allocs((LIRAlloc("wz", C128, shape=(n,)),))
        k_nested = _make_kernel_with_allocs(
            (),
            extra_body=(
                LIRFor("i", 0, n, body=(LIRAlloc("wnest", F64, shape=(n,)),)),
            ),
        )
        for k in (k_2d, k_cpx, k_nested):
            with pytest.raises(LIRCapabilityError, match="dynamic"):
                emit_wasm_c(k)

    def test_oversized_single_and_cumulative_static_alloc_rejected(self) -> None:
        over_f64 = WASM_STACK_ALLOC_LIMIT_BYTES // 8 + 1
        k_over = _make_kernel_with_allocs((LIRAlloc("wbig", F64, shape=(over_f64,)),))
        with pytest.raises(LIRCapabilityError, match="WASM stack limit"):
            emit_wasm_c(k_over)

        over_c128 = WASM_STACK_ALLOC_LIMIT_BYTES // 16 + 1
        k_cpx = _make_kernel_with_allocs(
            (LIRAlloc("wbig_z", C128, shape=(over_c128,)),)
        )
        with pytest.raises(LIRCapabilityError, match="WASM stack limit"):
            emit_wasm_c(k_cpx)

        chunk_f64 = WASM_STACK_ALLOC_LIMIT_BYTES // 8
        too_many = (
            WASM_STACK_ALLOC_CUMULATIVE_LIMIT_BYTES // WASM_STACK_ALLOC_LIMIT_BYTES + 1
        )
        k_cum = _make_kernel_with_allocs(
            tuple(
                LIRAlloc(f"c{idx}", F64, shape=(chunk_f64,))
                for idx in range(too_many)
            )
        )
        with pytest.raises(LIRCapabilityError, match="cumulative stack"):
            emit_wasm_c(k_cum)

    @pytest.mark.parametrize("bad_dim", [0, -2])
    def test_nonpositive_static_extent_rejected(self, bad_dim: int) -> None:
        k = _make_kernel_with_allocs(
            (LIRAlloc("wbad", F64, shape=(LIRConst(bad_dim, I64),)),)
        )
        with pytest.raises(LIRCapabilityError, match="non-positive"):
            emit_wasm_c(k)

    def test_shared_and_global_buffer_alloc_rejected_in_wasm_c(self) -> None:
        k_shared = _make_kernel_with_allocs(
            (
                LIRAlloc(
                    "sbuf",
                    F64,
                    shape=(LIRConst(8, I64),),
                    address_space=AddressSpace.SHARED,
                ),
            )
        )
        with pytest.raises(LIRCapabilityError, match="SHARED"):
            emit_wasm_c(k_shared)

        k_global = _make_kernel_with_allocs(
            (
                LIRAlloc(
                    "gbuf",
                    F64,
                    shape=(LIRConst(8, I64),),
                    address_space=AddressSpace.GLOBAL,
                ),
            )
        )
        with pytest.raises(LIRCapabilityError, match="GLOBAL"):
            emit_wasm_c(k_global)


# ===========================================================================
# 5. Compiler (-Wvla -Werror) and live execution parity checks for wasm_c
# ===========================================================================


class TestWasmCCompilerAndParity:
    def test_wasm_c_compiles_cleanly_with_wvla_werror_and_matches_numpy(
        self, tmp_path: Path
    ) -> None:
        k = _make_static_private_roundtrip_kernel(
            shape=(8, 4), dtype=F64, with_init=True, name="wasm_static_2d"
        )
        src = emit_wasm_c(k)
        assert "double tmp[32];" in src

        src_path = tmp_path / "wasm_static_2d.c"
        src_path.write_text(src, encoding="utf-8")

        # 1) Verify freestanding wasm32 syntax with -Wvla -Werror if clang exists.
        clang = shutil.which("clang")
        if clang is not None:
            probe = subprocess.run(
                [
                    clang,
                    "--target=wasm32",
                    "-std=c99",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Wvla",
                    "-Werror",
                    "-fsyntax-only",
                    str(src_path),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            assert probe.returncode == 0, (
                f"clang --target=wasm32 failed:\n{probe.stderr}\nSOURCE:\n{src}"
            )

        # 2) Compile and execute on host C compiler with -Wvla -Werror for parity.
        cc = _find_c_compiler()
        if cc is None:
            pytest.skip("No host C compiler available")

        suffix = ".dylib" if sys.platform == "darwin" else ".so"
        lib_path = tmp_path / f"libwasm_static_2d{suffix}"
        res = subprocess.run(
            [
                cc,
                "-std=c99",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Wvla",
                "-Werror",
                "-shared",
                "-fPIC",
                str(src_path),
                "-o",
                str(lib_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, (
            f"Host C compilation failed:\n{res.stderr}\nSOURCE:\n{src}"
        )

        lib = ctypes.CDLL(str(lib_path))
        fn = lib.wasm_static_2d
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        x = np.linspace(-3.0, 5.0, 32, dtype=np.float64)
        y = np.zeros_like(x)
        fn(
            x.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            y.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        np.testing.assert_allclose(y, x + 2.0, rtol=1e-14, atol=1e-14)

    def test_wasm_c_complex128_static_alloc_compiles_with_wvla_werror(
        self, tmp_path: Path
    ) -> None:
        kc = _make_static_private_roundtrip_kernel(
            extent=16, dtype=C128, with_init=True, name="wasm_static_c128"
        )
        src = emit_wasm_c(kc)
        assert "double tmp[32];" in src

        src_path = tmp_path / "wasm_static_c128.c"
        src_path.write_text(src, encoding="utf-8")

        clang = shutil.which("clang")
        if clang is not None:
            res = subprocess.run(
                [
                    clang,
                    "--target=wasm32",
                    "-std=c99",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Wvla",
                    "-Werror",
                    "-fsyntax-only",
                    str(src_path),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            assert res.returncode == 0, (
                f"clang --target=wasm32 failed:\n{res.stderr}\nSOURCE:\n{src}"
            )
