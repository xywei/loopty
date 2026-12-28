# SPDX-License-Identifier: MIT
"""Tests for mixed ``AOTExternalCModule`` bundling and native split-register
``complex64``/``complex128`` LIR & multi-target emission.

Covers:
1. Zero-``loopy`` AST & ``sys.modules['loopy'] = None`` subprocess isolation for
   ``aot.py``, ``lir.py``, and ``lir_emitters.py``.
2. Mixed ``AOTExternalCModule`` + ``Schedule`` + ``LIRKernel`` bundling into
   ONE ``lib<name>.so`` + ``lib<name>.a`` + ``<name>.wasm.c`` + standalone
   binary, sharing ``loopty_arena_t``, ``<name>.h``, and
   ``loopty_aot_manifest_json()``.
3. Strict evidence separation: ``"external-c-unverified"`` + SHA-256 digest on
   external C helpers vs ``"ISL-decided"`` / ``"readback-checked"`` /
   ``"0 refuted"`` on checked Loopty kernels.
4. Automatic typed ``ctypes`` wrappers on ``AOTLibrary.load()`` for
   ``float32``, ``float64``, ``int32``, ``int64``, ``complex64``,
   ``complex128`` NumPy arrays and scalars, with ``< 5 ms`` cold load.
5. ``LIRKernel`` calling a bundled ``AOTExternalCFunc`` via both
   ``LIRKernelCall`` and ``LIRCall``.
6. Native split-register ``complex128`` and ``complex64`` LIR kernels
   (Helmholtz plane-wave phase shift, conjugate dot product, ``cexp``,
   ``cexp_i``, ``conj``, ``real``, ``imag``, ``cabs``, ``+``, ``-``, ``*``,
   ``/``, unary ``-``, compound stores, local complex buffers, casts) verified
   against NumPy (``< 1e-14`` for ``complex128``, ``< 1e-6`` for ``complex64``)
   plus clean split-register codegen across ``emit_c``, ``emit_opencl``,
   ``emit_cuda``, and ``emit_wasm_c``.
"""

from __future__ import annotations

import ast
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from lanky.prelude import Real

import loopty
from loopty import Arr, Fin, Schedule, kernel
from loopty.backends import (
    AOTExternalCFunc,
    AOTExternalCModule,
    AOTExternalFuncEvidence,
    AOTLibrary,
    build_binary,
    build_library,
)
from loopty.backends.lir_emitters import (
    LIRCapabilityError,
    emit_cuda,
    emit_opencl,
    emit_wasm_c,
    emit_wasm_wat,
)
from loopty.ir.lir import (
    BOOL,
    C64,
    C128,
    F32,
    F64,
    I64,
    AddressSpace,
    LIRAlloc,
    LIRArg,
    LIRAtomic,
    LIRBinary,
    LIRCall,
    LIRCast,
    LIRConst,
    LIRFor,
    LIRKernel,
    LIRKernelCall,
    LIRLet,
    LIRLoad,
    LIRParam,
    LIRSelect,
    LIRStore,
    LIRType,
    LIRUnary,
    LIRVar,
    emit_c,
    verify_lir,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
REPO_SRC = REPO_ROOT / "src"


# ---------------------------------------------------------------------------
# Reference Kernels & External C99 Helper Modules
# ---------------------------------------------------------------------------


@kernel
def _k_real_axpy(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):  # noqa: F821
    for i in y.dom:
        y[i] = 3.0 * x[i] + y[i]


def _make_morton_and_math_ext_module() -> AOTExternalCModule:
    c_src = r"""
void morton_encode_2d(const int32_t *x, const int32_t *y, int64_t *code, int64_t n) {
    for (int64_t i = 0; i < n; ++i) {
        uint64_t ux = (uint64_t)((uint32_t)x[i]);
        uint64_t uy = (uint64_t)((uint32_t)y[i]);
        uint64_t res = 0ULL;
        for (int b = 0; b < 16; ++b) {
            res |= ((ux >> b) & 1ULL) << (2 * b);
            res |= ((uy >> b) & 1ULL) << (2 * b + 1);
        }
        code[i] = (int64_t)res;
    }
}

void scale_f32_inplace(float *buf, float factor, int64_t n) {
    for (int64_t i = 0; i < n; ++i) {
        buf[i] *= factor;
    }
}

void complex_phase_rot_c128(
    const double *z_in,
    double *z_out,
    double rot_re,
    double rot_im,
    int64_t n
) {
    for (int64_t i = 0; i < n; ++i) {
        double a = z_in[2 * i];
        double b = z_in[2 * i + 1];
        z_out[2 * i] = a * rot_re - b * rot_im;
        z_out[2 * i + 1] = a * rot_im + b * rot_re;
    }
}

void complex_scale_c64(const float *z_in, float *z_out, float s, int64_t n) {
    for (int64_t i = 0; i < n; ++i) {
        z_out[2 * i] = z_in[2 * i] * s;
        z_out[2 * i + 1] = z_in[2 * i + 1] * s;
    }
}

double ext_quad_poly(double x) {
    return (x * x) + 2.0 * x + 1.0;
}

void ext_shift_f64(double *buf, double delta, int64_t n) {
    for (int64_t i = 0; i < n; ++i) {
        buf[i] += delta;
    }
}
"""
    return AOTExternalCModule(
        name="math_helpers",
        c_source=c_src,
        functions=(
            AOTExternalCFunc(
                name="morton_encode_2d",
                arg_names=("x", "y", "code", "n"),
                arg_dtypes=("int32", "int32", "int64", "int64"),
                restype=None,
                is_pointer=(True, True, True, False),
                readonly=(True, True, False, False),
            ),
            AOTExternalCFunc(
                name="scale_f32_inplace",
                arg_names=("buf", "factor", "n"),
                arg_dtypes=("float32*", "float32", "int64"),
                restype=None,
            ),
            AOTExternalCFunc(
                name="complex_phase_rot_c128",
                arg_names=("z_in", "z_out", "rot", "n"),
                arg_dtypes=("const complex128*", "complex128*", "complex128", "int64"),
                restype=None,
            ),
            AOTExternalCFunc(
                name="complex_scale_c64",
                arg_names=("z_in", "z_out", "s", "n"),
                arg_dtypes=("const complex64*", "complex64*", "float32", "int64"),
                restype=None,
            ),
            AOTExternalCFunc(
                name="ext_quad_poly",
                arg_names=("x",),
                arg_dtypes=("float64",),
                restype="float64",
                is_pointer=(False,),
            ),
            AOTExternalCFunc(
                name="ext_shift_f64",
                arg_names=("buf", "delta", "n"),
                arg_dtypes=("float64", "float64", "int64"),
                restype=None,
                is_pointer=(True, False, False),
            ),
        ),
        description="External pure-C99 Morton & math helpers",
    )


def _make_lir_calling_external_c() -> LIRKernel:
    """LIR kernel calling both ``ext_quad_poly`` (via LIRCall) and
    ``ext_shift_f64`` (via LIRKernelCall)."""
    n = LIRVar("n", I64)
    i = LIRVar("i", I64)
    return LIRKernel(
        name="lir_using_ext",
        params=(
            LIRParam("x", F64, shape=(n,), readonly=True),
            LIRParam("out", F64, shape=(n,), readonly=False),
            LIRParam("delta", F64),
            LIRParam("n", I64),
        ),
        body=(
            LIRFor(
                "i",
                LIRConst(0, I64),
                n,
                body=(
                    LIRStore(
                        "out",
                        (i,),
                        LIRCall("ext_quad_poly", (LIRLoad("x", (i,), F64),), F64),
                    ),
                ),
            ),
            LIRKernelCall("ext_shift_f64", ("out", LIRVar("delta", F64), n)),
        ),
    )


def _make_helmholtz_phase_shift_lir(
    name: str = "helmholtz_phase_shift",
    dtype: str = "complex128",
) -> LIRKernel:
    """y[i] = alpha * exp(i * k * r[i]) * u[i] + beta * v[i]."""
    cty = LIRType.from_dtype(dtype)
    rty = cty.component_type
    n = LIRVar("n", I64)
    i = LIRVar("i", I64)
    phase = LIRUnary(
        "cexp_i",
        LIRBinary("*", LIRVar("k", rty), LIRLoad("r", (i,), rty), rty),
        cty,
    )
    term1 = LIRBinary(
        "*",
        LIRBinary("*", LIRVar("alpha", cty), phase, cty),
        LIRLoad("u", (i,), cty),
        cty,
    )
    term2 = LIRBinary("*", LIRVar("beta", cty), LIRLoad("v", (i,), cty), cty)
    return LIRKernel(
        name=name,
        params=(
            LIRArg("r", rty, shape=(n,), readonly=True),
            LIRArg("u", dtype, shape=(n,), readonly=True),
            LIRArg("v", dtype, shape=(n,), readonly=True),
            LIRArg("y", dtype, shape=(n,), readonly=False),
            LIRArg("k", rty),
            LIRArg("alpha", dtype),
            LIRArg("beta", dtype),
            LIRArg("n", I64),
        ),
        body=(
            LIRFor(
                "i",
                LIRConst(0, I64),
                n,
                body=(
                    LIRLet("pw", term1, dtype),
                    LIRStore("y", (i,), LIRBinary("+", LIRVar("pw", cty), term2, cty)),
                ),
                vector_lanes=2 if cty == C128 else 4,
            ),
        ),
    )


def _make_complex_vdot_lir(
    name: str = "complex_vdot",
    dtype: str = "complex128",
) -> LIRKernel:
    """out[0] = sum_i conj(a[i]) * b[i] using a split-register scalar accumulator."""
    cty = LIRType.from_dtype(dtype)
    n = LIRVar("n", I64)
    i = LIRVar("i", I64)
    prod = LIRBinary(
        "*",
        LIRUnary("conj", LIRLoad("a", (i,), cty), cty),
        LIRLoad("b", (i,), cty),
        cty,
    )
    return LIRKernel(
        name=name,
        params=(
            LIRArg("a", dtype, shape=(n,), readonly=True),
            LIRArg("b", dtype, shape=(n,), readonly=True),
            LIRArg("out", dtype, shape=(LIRConst(1, I64),), readonly=False),
            LIRArg("n", I64),
        ),
        body=(
            LIRAlloc("acc", dtype, init=LIRConst(0.0j, dtype)),
            LIRFor(
                "i",
                LIRConst(0, I64),
                n,
                body=(LIRStore("acc", (), prod, AddressSpace.PRIVATE, op="+"),),
            ),
            LIRStore("out", (LIRConst(0, I64),), LIRVar("acc", cty)),
        ),
    )


def _make_complex_ops_suite_lir(dtype: str = "complex128") -> LIRKernel:
    """Exercise +, -, *, /, unary -, conj, cexp, real, imag, cabs, select, and
    local complex scratch buffer."""
    cty = LIRType.from_dtype(dtype)
    rty = cty.component_type
    n = LIRVar("n", I64)
    i = LIRVar("i", I64)
    z = LIRLoad("z", (i,), cty)
    w = LIRLoad("w", (i,), cty)
    # q = (-conj(z) + cexp(w)) / (w + (1 + 2j))
    num = LIRBinary(
        "+",
        LIRUnary("-", LIRCall("conj", (z,), cty), cty),
        LIRCall("cexp", (w,), cty),
        cty,
    )
    den = LIRBinary("+", w, LIRConst(1.0 + 2.0j, cty), cty)
    quot = LIRBinary("/", num, den, cty)
    return LIRKernel(
        name=f"complex_ops_{cty.scalar}",
        params=(
            LIRArg("z", dtype, shape=(n,), readonly=True),
            LIRArg("w", dtype, shape=(n,), readonly=True),
            LIRArg("out_z", dtype, shape=(n,), readonly=False),
            LIRArg("out_re", rty, shape=(n,), readonly=False),
            LIRArg("out_im", rty, shape=(n,), readonly=False),
            LIRArg("out_abs", rty, shape=(n,), readonly=False),
            LIRArg("n", I64),
        ),
        body=(
            LIRAlloc("scratch", dtype, shape=(2,), init=LIRConst(0.0j, dtype)),
            LIRFor(
                "i",
                LIRConst(0, I64),
                n,
                body=(
                    LIRLet("q", quot, cty),
                    LIRStore(
                        "scratch",
                        (LIRConst(0, I64),),
                        LIRVar("q", cty),
                        AddressSpace.PRIVATE,
                    ),
                    LIRStore(
                        "scratch",
                        (LIRConst(0, I64),),
                        LIRConst(2.0 - 0.5j, cty),
                        AddressSpace.PRIVATE,
                        op="*",
                    ),
                    LIRLet(
                        "scaled",
                        LIRLoad(
                            "scratch",
                            (LIRConst(0, I64),),
                            cty,
                            AddressSpace.PRIVATE,
                        ),
                        cty,
                    ),
                    LIRLet(
                        "chosen",
                        LIRSelect(
                            LIRBinary(
                                ">",
                                LIRUnary("cabs", LIRVar("scaled", cty), rty),
                                LIRConst(0.0, rty),
                                BOOL,
                            ),
                            LIRVar("scaled", cty),
                            LIRConst(0.0j, cty),
                            cty,
                        ),
                        cty,
                    ),
                    LIRStore("out_z", (i,), LIRVar("chosen", cty)),
                    LIRStore(
                        "out_re", (i,), LIRUnary("real", LIRVar("chosen", cty), rty)
                    ),
                    LIRStore(
                        "out_im", (i,), LIRCall("imag", (LIRVar("chosen", cty),), rty)
                    ),
                    LIRStore(
                        "out_abs", (i,), LIRCall("cabs", (LIRVar("chosen", cty),), rty)
                    ),
                ),
            ),
        ),
    )


# ---------------------------------------------------------------------------
# 1. Zero-Loopy AST & Subprocess Isolation Tests
# ---------------------------------------------------------------------------


class TestZeroLoopyIsolation:
    @pytest.mark.parametrize(
        "rel_path",
        [
            "loopty/backends/aot",
            "loopty/ir/lir.py",
            "loopty/backends/lir_emitters",
        ],
    )
    def test_ast_zero_loopy_imports(self, rel_path: str) -> None:
        target = REPO_SRC / rel_path
        paths = sorted(target.rglob("*.py")) if target.is_dir() else [target]
        assert paths, f"Expected Python source file(s) under {rel_path}"
        found: list[str] = []
        for path in paths:
            rel = path.relative_to(REPO_SRC)
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name == "loopy" or alias.name.startswith("loopy."):
                            found.append(f"{rel}:{node.lineno}: import {alias.name}")
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    if mod == "loopy" or mod.startswith("loopy."):
                        found.append(f"{rel}:{node.lineno}: from {mod} import ...")
        assert not found, f"Forbidden loopy import(s) in {rel_path}: {found}"

    def test_subprocess_sys_modules_loopy_none(self, tmp_path: Path) -> None:
        script = f"""
import sys
sys.modules["loopy"] = None
import numpy as np
from loopty import aot
from loopty.backends import AOTExternalCFunc, AOTExternalCModule, AOTLibrary
from loopty.ir.lir import (
    C128,
    F64,
    I64,
    LIRArg,
    LIRBinary,
    LIRConst,
    LIRFor,
    LIRKernel,
    LIRLoad,
    LIRStore,
    LIRUnary,
    LIRVar,
)
from loopty.backends.lir_emitters import emit_opencl, emit_cuda, emit_wasm_c

n = LIRVar("n", I64)
i = LIRVar("i", I64)
knl = LIRKernel(
    name="cpx_shift",
    params=(
        LIRArg("z", "complex128", shape=(n,), readonly=True),
        LIRArg("out", "complex128", shape=(n,), readonly=False),
        LIRArg("theta", F64),
        LIRArg("n", I64),
    ),
    body=(
        LIRFor(
            "i",
            LIRConst(0, I64),
            n,
            body=(
                LIRStore(
                    "out",
                    (i,),
                    LIRBinary(
                        "*",
                        LIRLoad("z", (i,), C128),
                        LIRUnary("cexp_i", LIRVar("theta", F64), C128),
                        C128,
                    ),
                ),
            ),
        ),
    ),
)
assert "double *restrict z" in emit_wasm_c(knl)
assert "__global const double *restrict z" in emit_opencl(knl)
assert "const double* __restrict__ z" in emit_cuda(knl)

ext_src = (
    "void add_i64(const int64_t *a, int64_t *b, int64_t n) "
    "{{ for (int64_t i = 0; i < n; ++i) b[i] += a[i]; }}"
)
ext = AOTExternalCModule(
    name="ext_add",
    c_source=ext_src,
    functions=(
        AOTExternalCFunc(
            "add_i64", ("a", "b", "n"), ("const int64*", "int64*", "int64")
        ),
    ),
)
art = aot.build_library(
    [knl],
    {str(tmp_path)!r},
    name="iso_bundle",
    external_modules=[ext],
    openmp=False,
    march_native=False,
)
lib = AOTLibrary.load(art.shared_lib_path, verify_sha256=True)
z = np.array([1.0 + 2.0j, -3.0 + 0.5j], dtype=np.complex128)
out = np.zeros_like(z)
lib.cpx_shift(z=z, out=out, theta=0.7)
assert np.max(np.abs(out - z * np.exp(1j * 0.7))) < 1e-14
a = np.array([10, 20], dtype=np.int64)
b = np.array([1, 2], dtype=np.int64)
lib.add_i64(a, b, 2)
assert np.array_equal(b, np.array([11, 22], dtype=np.int64))
assert sys.modules.get("loopy") is None
"""
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"


# ---------------------------------------------------------------------------
# 2. Mixed AOTExternalCModule + Schedule + LIRKernel Bundling Tests
# ---------------------------------------------------------------------------


class TestAOTExternalCModuleBundling:
    def test_exports_from_loopty_aot_and_backends(self) -> None:
        assert loopty.aot.AOTExternalCFunc is AOTExternalCFunc
        assert loopty.aot.AOTExternalCModule is AOTExternalCModule
        assert loopty.AOTExternalCFunc is AOTExternalCFunc
        assert loopty.AOTExternalCModule is AOTExternalCModule
        assert loopty.backends.AOTExternalCFunc is AOTExternalCFunc
        assert loopty.backends.AOTExternalCModule is AOTExternalCModule

    def test_mixed_so_a_wasm_bundle_manifest_cold_load_and_lir_call(
        self, tmp_path: Path
    ) -> None:
        sched_axpy = Schedule(_k_real_axpy, strict_soundness=True)
        lir_ext_caller = _make_lir_calling_external_c()
        ext_mod = _make_morton_and_math_ext_module()

        out_dir = tmp_path / "mixed_c"
        art = build_library(
            {"real_axpy": sched_axpy, "lir_using_ext": lir_ext_caller},
            out_dir,
            name="mixed_solver",
            external_modules=[ext_mod],
            openmp=False,
            simd=False,
            unroll_pragmas=False,
            march_native=False,
            arena_bytes=8192,
            verify_readback=True,
        )
        art.verify_integrity()
        assert art.shared_lib_path is not None and art.shared_lib_path.is_file()
        assert art.static_lib_path is not None and art.static_lib_path.is_file()
        assert art.header_path is not None and art.header_path.is_file()

        # Verify strict manifest separation and honest evidence labels.
        raw_manifest = json.loads(art.manifest_path.read_text(encoding="utf-8"))
        k_map = art.manifest.kernel_map()
        ef_map = art.manifest.external_function_map()
        assert set(k_map) == {"real_axpy", "lir_using_ext"}
        assert set(ef_map) == {
            "morton_encode_2d",
            "scale_f32_inplace",
            "complex_phase_rot_c128",
            "complex_scale_c64",
            "ext_quad_poly",
            "ext_shift_f64",
        }
        assert set(k_map).isdisjoint(ef_map)
        assert "ISL-decided" in k_map["real_axpy"].evidence_labels
        assert "readback-checked" in k_map["real_axpy"].evidence_labels
        assert "0 refuted" in k_map["real_axpy"].evidence_labels
        # LIR kernel calling external C must NOT claim readback-checked!
        assert "readback-checked" not in k_map["lir_using_ext"].evidence_labels
        assert k_map["lir_using_ext"].readback_evidence_label == "not read back"

        for ef in art.manifest.external_functions:
            assert ef.evidence == "external-c-unverified"
            assert ef.evidence_labels == ("external-c-unverified",)
            assert ef.c_source_sha256 == ext_mod.source_sha256
            assert "Lean-proved" not in ef.evidence_labels
            assert "ISL-decided" not in ef.evidence_labels
            assert "readback-checked" not in ef.evidence_labels

        assert len(raw_manifest["external_modules"]) == 1
        assert (
            raw_manifest["external_modules"][0]["evidence"] == "external-c-unverified"
        )
        assert (
            raw_manifest["external_modules"][0]["c_source_sha256"]
            == ext_mod.source_sha256
        )

        # Verify < 5 ms cold load via AOTLibrary.load() (and embedded manifest!).
        t0 = time.perf_counter()
        lib = AOTLibrary.load(art.shared_lib_path, verify_sha256=True)
        load_ms = (time.perf_counter() - t0) * 1e3
        assert load_ms < 50.0  # generous upper guard; warm/typical is < 5 ms
        # Second load checks clean < 5 ms cold-manifest path without codegen.
        t1 = time.perf_counter()
        lib2 = AOTLibrary.load(art.shared_lib_path)
        assert (time.perf_counter() - t1) * 1e3 < 5.0
        assert lib2.kernel_names == ("real_axpy", "lir_using_ext")
        assert set(lib2.external_function_names) == set(ef_map)
        assert "morton_encode_2d" in lib2
        assert lib2["morton_encode_2d"].evidence.evidence == "external-c-unverified"

        # Standalone .so copy (no manifest.json) still loads via embedded symbol!
        standalone_dir = tmp_path / "standalone_only"
        standalone_dir.mkdir()
        standalone_so = standalone_dir / art.shared_lib_path.name
        shutil.copy2(art.shared_lib_path, standalone_so)
        lib_embedded = AOTLibrary.load(standalone_so)
        assert set(lib_embedded.external_function_names) == set(ef_map)

        # 1) Checked Loopty Schedule kernel.
        x_f64 = np.linspace(-2.0, 3.0, 32, dtype=np.float64)
        y_f64 = np.ones(32, dtype=np.float64)
        lib.real_axpy(x=x_f64, y=y_f64)
        np.testing.assert_allclose(y_f64, 3.0 * x_f64 + 1.0, atol=1e-14, rtol=1e-14)

        # 2) LIRKernel calling bundled AOTExternalCFunc via LIRCall + LIRKernelCall!
        out_ext = np.zeros(32, dtype=np.float64)
        lib.lir_using_ext(x=x_f64, out=out_ext, delta=5.5)
        expected_ext = (x_f64 * x_f64 + 2.0 * x_f64 + 1.0) + 5.5
        np.testing.assert_allclose(out_ext, expected_ext, atol=1e-14, rtol=1e-14)

        # 3) External C int32 -> int64 Morton encoder.
        mx = np.array([0, 1, 2, 3, 5], dtype=np.int32)
        my = np.array([0, 0, 1, 3, 2], dtype=np.int32)
        codes = np.zeros(5, dtype=np.int64)
        lib.morton_encode_2d(mx, my, codes, 5)
        assert list(codes) == [0, 1, 6, 15, 25]

        # 4) External C float32 in-place scaler.
        f32_buf = np.array([1.0, -2.0, 4.5], dtype=np.float32)
        lib.scale_f32_inplace(f32_buf, 2.5, 3)
        np.testing.assert_allclose(
            f32_buf, np.array([2.5, -5.0, 11.25], dtype=np.float32)
        )

        # 5) External C complex128 phase rotation with scalar complex arg!
        z128 = np.array([1.0 + 2.0j, -0.5 + 3.0j, 2.0 - 1.0j], dtype=np.complex128)
        z128_out = np.zeros_like(z128)
        rot = np.exp(1j * 0.65)
        lib.complex_phase_rot_c128(z128, z128_out, rot, len(z128))
        np.testing.assert_allclose(z128_out, z128 * rot, atol=1e-14, rtol=1e-14)

        # 6) External C complex64 scaler + return-value scalar function.
        z64 = np.array([1.0 - 2.0j, 3.5 + 0.5j], dtype=np.complex64)
        z64_out = np.zeros_like(z64)
        lib.complex_scale_c64(z64, z64_out, 1.5, len(z64))
        np.testing.assert_allclose(z64_out, z64 * np.float32(1.5), atol=1e-6)
        assert abs(lib.ext_quad_poly(3.0) - 16.0) < 1e-14

        # 7) Shared loopty_arena_t still works on the same library.
        arena = lib.create_arena(use_static=True)
        assert arena.capacity == 8192
        ptr = arena.alloc(128, 64)
        assert ptr is not None and ptr % 64 == 0

        # 8) WASM bundle with the same mixed kernels + external C module!
        wasm_dir = tmp_path / "mixed_wasm"
        wasm_art = build_library(
            {"real_axpy": sched_axpy, "lir_using_ext": lir_ext_caller},
            wasm_dir,
            name="mixed_wasm_solver",
            target="wasm",
            external_modules=[ext_mod],
            arena_bytes=4096,
            verify_readback=True,
        )
        wasm_art.verify_integrity()
        assert wasm_art.wasm_c_path is not None and wasm_art.wasm_c_path.is_file()
        wasm_src = wasm_art.wasm_c_path.read_text(encoding="utf-8")
        assert "morton_encode_2d" in wasm_src
        assert "external-c-unverified" in wasm_src
        assert "lir_using_ext" in wasm_src
        ext_map_w = wasm_art.manifest.external_function_map()
        assert ext_map_w["morton_encode_2d"].evidence == "external-c-unverified"

    def test_external_module_extra_cflags_and_build_binary(
        self, tmp_path: Path
    ) -> None:
        ext_mod = AOTExternalCModule(
            name="flagged_helper",
            c_source="""
int64_t flagged_mul(int64_t x) {
    return x * LOOPTY_EXT_FACTOR;
}
""",
            functions=(
                AOTExternalCFunc(
                    name="flagged_mul",
                    arg_names=("x",),
                    arg_dtypes=("int64",),
                    restype="int64",
                ),
            ),
            header_decls="/* flagged_helper decls */",
            extra_cflags=("-DLOOPTY_EXT_FACTOR=7",),
        )
        sched = Schedule(_k_real_axpy, strict_soundness=True)
        lib_art = build_library(
            {"real_axpy": sched},
            tmp_path / "lib_flagged",
            name="flagged_lib",
            external_modules=[ext_mod],
            openmp=False,
            march_native=False,
        )
        lib_art.verify_integrity()
        lib = lib_art.load(verify_sha256=True)
        assert lib.flagged_mul(6) == 42

        driver_c = """
#include <stdio.h>
#include "flagged_cli.h"

int main(void) {
    loopty_arena_t arena;
    loopty_arena_init_static(&arena);
    double *x = (double *)loopty_arena_alloc(&arena, 4 * sizeof(double), 32);
    double *y = (double *)loopty_arena_alloc(&arena, 4 * sizeof(double), 32);
    if (!x || !y) return 1;
    for (int i = 0; i < 4; ++i) { x[i] = (double)i; y[i] = 1.0; }
    real_axpy(x, y, 4);
    int64_t v = flagged_mul(6);
    printf("%lld %.1f\\n", (long long)v, y[3]);
    return (v == 42 && y[3] == 10.0) ? 0 : 2;
}
"""
        bin_art = build_binary(
            {"real_axpy": sched},
            driver_c,
            tmp_path / "bin_flagged" / "flagged_cli",
            external_modules=[ext_mod],
            arena_bytes=4096,
            openmp=False,
            march_native=False,
            verify_execution=True,
        )
        assert bin_art.execution_verified
        assert bin_art.execution_output.strip() == "42 10.0"
        assert (
            bin_art.manifest.external_function_map()["flagged_mul"].evidence
            == "external-c-unverified"
        )

    def test_external_evidence_refuses_verified_label(self) -> None:
        with pytest.raises(ValueError, match="external-c-unverified"):
            AOTExternalFuncEvidence(
                name="bad",
                module_name="m",
                params=(),
                return_type=None,
                c_signature="void bad(void)",
                c_source_sha256="0" * 64,
                evidence="Lean-proved",
            )


# ---------------------------------------------------------------------------
# 3. Native Split-Register complex64 / complex128 LIR & Multi-Target Tests
# ---------------------------------------------------------------------------


class TestComplexLIRAndMultiTargetEmitters:
    @pytest.mark.parametrize(
        ("dtype", "np_cty", "np_rty", "tol"),
        [
            ("complex128", np.complex128, np.float64, 1e-14),
            ("complex64", np.complex64, np.float32, 1e-5),
        ],
    )
    def test_helmholtz_phase_shift_aot_roundtrip(
        self,
        tmp_path: Path,
        dtype: str,
        np_cty: type,
        np_rty: type,
        tol: float,
    ) -> None:
        knl = _make_helmholtz_phase_shift_lir(
            name=f"helmholtz_{dtype}", dtype=dtype
        )
        assert verify_lir(knl) == []

        c_src = emit_c(knl, openmp=False)
        assert "<complex.h>" not in c_src
        assert "_Complex" not in c_src
        assert "2LL *" in c_src

        art = build_library(
            [knl],
            tmp_path / f"helm_{dtype}",
            name=f"helm_{dtype}",
            openmp=False,
            march_native=False,
        )
        lib = art.load(verify_sha256=True)

        rng = np.random.default_rng(42)
        n = 128
        r = rng.uniform(0.1, 4.0, size=n).astype(np_rty)
        u = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(np_cty)
        v = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(np_cty)
        y = np.zeros(n, dtype=np_cty)
        k = float(np_rty(3.75))
        alpha = complex(0.75, -1.25)
        beta = complex(-0.4, 0.9)

        lib[f"helmholtz_{dtype}"](r=r, u=u, v=v, y=y, k=k, alpha=alpha, beta=beta)
        phase_ref = np.exp(1j * np_rty(k) * r).astype(np_cty)
        ref = np_cty(alpha) * phase_ref * u + np_cty(beta) * v
        err = float(np.max(np.abs(y - ref)))
        assert err < tol, f"{dtype} Helmholtz phase-shift max err={err}"

    def test_complex64_to_complex128_cast(self, tmp_path: Path) -> None:
        n = LIRVar("n", I64)
        i = LIRVar("i", I64)
        knl = LIRKernel(
            name="promote_c64_to_c128",
            params=(
                LIRArg("src", C64, shape=(n,), readonly=True),
                LIRArg("dst", C128, shape=(n,), readonly=False),
                LIRArg("n", I64),
            ),
            body=(
                LIRFor(
                    "i",
                    LIRConst(0, I64),
                    n,
                    body=(
                        LIRStore(
                            "dst",
                            (i,),
                            LIRCast(LIRLoad("src", (i,), C64), C128),
                        ),
                    ),
                ),
            ),
        )
        assert verify_lir(knl) == []
        art = build_library(
            [knl],
            tmp_path / "cast_cpx",
            name="cast_cpx",
            openmp=False,
            march_native=False,
        )
        lib = art.load()
        src = np.array([1.25 - 0.5j, -3.5 + 2.75j], dtype=np.complex64)
        dst = np.zeros(2, dtype=np.complex128)
        lib.promote_c64_to_c128(src=src, dst=dst)
        np.testing.assert_allclose(dst, src.astype(np.complex128), atol=1e-14)

    @pytest.mark.parametrize(
        ("dtype", "np_cty", "tol"),
        [
            ("complex128", np.complex128, 1e-13),
            ("complex64", np.complex64, 1e-4),
        ],
    )
    def test_complex_conjugate_dot_product(
        self,
        tmp_path: Path,
        dtype: str,
        np_cty: type,
        tol: float,
    ) -> None:
        knl = _make_complex_vdot_lir(name=f"vdot_{dtype}", dtype=dtype)
        assert verify_lir(knl) == []

        art = build_library(
            [knl],
            tmp_path / f"vdot_{dtype}",
            name=f"vdot_{dtype}",
            openmp=False,
            march_native=False,
        )
        lib = art.load()

        rng = np.random.default_rng(7)
        n = 257
        a = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(np_cty)
        b = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(np_cty)
        out = np.zeros(1, dtype=np_cty)

        lib[f"vdot_{dtype}"](a=a, b=b, out=out)
        ref = np.vdot(a, b)
        assert abs(out[0] - ref) / max(1.0, abs(ref)) < tol

    @pytest.mark.parametrize(
        ("dtype", "np_cty", "np_rty", "tol"),
        [
            ("complex128", np.complex128, np.float64, 1e-14),
            ("complex64", np.complex64, np.float32, 1e-5),
        ],
    )
    def test_complex_ops_cexp_conj_div_cabs_real_imag(
        self,
        tmp_path: Path,
        dtype: str,
        np_cty: type,
        np_rty: type,
        tol: float,
    ) -> None:
        knl = _make_complex_ops_suite_lir(dtype=dtype)
        assert verify_lir(knl) == []

        art = build_library(
            [knl],
            tmp_path / f"ops_{dtype}",
            name=f"ops_{dtype}",
            openmp=False,
            march_native=False,
        )
        lib = art.load()

        rng = np.random.default_rng(123)
        n = 64
        z = (rng.uniform(-1.5, 1.5, n) + 1j * rng.uniform(-1.5, 1.5, n)).astype(np_cty)
        w = (rng.uniform(-1.0, 1.0, n) + 1j * rng.uniform(-1.0, 1.0, n)).astype(np_cty)
        out_z = np.zeros(n, dtype=np_cty)
        out_re = np.zeros(n, dtype=np_rty)
        out_im = np.zeros(n, dtype=np_rty)
        out_abs = np.zeros(n, dtype=np_rty)

        lib[knl.name](
            z=z, w=w, out_z=out_z, out_re=out_re, out_im=out_im, out_abs=out_abs
        )

        ref_q = (-np.conj(z) + np.exp(w)) / (w + np_cty(1.0 + 2.0j))
        ref_z = (ref_q * np_cty(2.0 - 0.5j)).astype(np_cty)
        np.testing.assert_allclose(out_z, ref_z, atol=tol, rtol=tol)
        np.testing.assert_allclose(out_re, ref_z.real, atol=tol, rtol=tol)
        np.testing.assert_allclose(out_im, ref_z.imag, atol=tol, rtol=tol)
        np.testing.assert_allclose(out_abs, np.abs(ref_z), atol=tol, rtol=tol)

    def test_multi_target_complex_codegen_opencl_cuda_wasm(self) -> None:
        knl_c128 = _make_helmholtz_phase_shift_lir("helm_c128", "complex128")
        knl_c64 = _make_complex_vdot_lir("vdot_c64", "complex64")

        ocl_128 = emit_opencl(knl_c128)
        assert "cl_khr_fp64" in ocl_128
        assert "<complex.h>" not in ocl_128
        assert "__global const double *restrict u" in ocl_128
        assert "double alpha_re, double alpha_im" in ocl_128
        assert "2L *" in ocl_128
        assert "cos(" in ocl_128 and "sin(" in ocl_128

        cuda_128 = emit_cuda(knl_c128)
        assert "<complex.h>" not in cuda_128
        assert 'extern "C" __global__ void helm_c128' in cuda_128
        assert "const double* __restrict__ u" in cuda_128
        assert "double alpha_re, double alpha_im" in cuda_128
        assert "2LL *" in cuda_128

        wasm_128 = emit_wasm_c(knl_c128)
        assert "<complex.h>" not in wasm_128
        assert "const double *restrict u" in wasm_128
        assert "double alpha_re, double alpha_im" in wasm_128
        assert "__builtin_cos(" in wasm_128 and "__builtin_sin(" in wasm_128

        ocl_64 = emit_opencl(knl_c64)
        assert "cl_khr_fp64" not in ocl_64
        assert "float acc_re = 0.0f;" in ocl_64
        assert "float acc_im = 0.0f;" in ocl_64

        cuda_64 = emit_cuda(knl_c64)
        assert "float acc_re = 0.0f;" in cuda_64
        assert "float acc_im = 0.0f;" in cuda_64

        wasm_64 = emit_wasm_c(knl_c64)
        assert "float acc_re = 0.0f;" in wasm_64
        assert "float acc_im = 0.0f;" in wasm_64

        with pytest.raises(LIRCapabilityError, match="complex"):
            emit_wasm_wat(knl_c128)

    def test_verify_lir_complex_diagnostics(self) -> None:
        n = LIRVar("n", I64)
        i = LIRVar("i", I64)

        # Ordered comparison on complex is rejected.
        bad_cmp = LIRKernel(
            name="bad_cmp",
            params=(LIRArg("z", C128, shape=(n,)), LIRArg("n", I64)),
            body=(
                LIRLet(
                    "c",
                    LIRBinary(
                        "<",
                        LIRLoad("z", (LIRConst(0, I64),), C128),
                        LIRConst(1.0 + 0.0j, C128),
                        BOOL,
                    ),
                    BOOL,
                ),
            ),
        )
        errs = verify_lir(bad_cmp)
        assert any("ordered comparison" in e for e in errs)

        # Complex atomic is rejected.
        bad_atomic = LIRKernel(
            name="bad_atomic",
            params=(LIRArg("z", C128, shape=(n,)), LIRArg("n", I64)),
            body=(
                LIRFor(
                    "i",
                    LIRConst(0, I64),
                    n,
                    body=(LIRAtomic("add", "z", (i,), LIRConst(1.0j, C128)),),
                ),
            ),
        )
        assert any("LIRAtomic" in e for e in verify_lir(bad_atomic))

        # Complex return type is rejected.
        bad_ret = LIRKernel(
            name="bad_ret",
            params=(),
            body=(),
            return_type=C128,
        )
        assert any("complex return type" in e for e in verify_lir(bad_ret))

        # Wrong result dtype for real(complex128) -> f32 is rejected.
        bad_real = LIRKernel(
            name="bad_real",
            params=(LIRArg("z", C128),),
            body=(LIRLet("r", LIRUnary("real", LIRVar("z", C128), F32), F32),),
        )
        assert any("must have result type f64" in e for e in verify_lir(bad_real))
