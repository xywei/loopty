# SPDX-License-Identifier: MIT
"""Deterministic tests for ``loopty.aot`` self-contained AOT builder & peer backends.

Covers:
1. Zero-``loopy`` AST guards on ``src/loopty/backends/aot.py`` and
   ``src/loopty/ir/lir.py``, plus fresh-subprocess isolation with ``loopy``
   blocked in ``sys.meta_path``.
2. Peer ``LIRBackend`` (``"lir"``) and ``LoopyBackend`` (``"loopy"``) on
   :class:`~loopty.backends.protocol.BackendRegistry`.
3. Multi-kernel AOT library builds (``.h``, ``.c``, ``lib*.so``/``.dylib``,
   ``lib*.a``, ``manifest.json``), ``< 1e-12`` numerical parity vs NumPy,
   embedded ``loopty_aot_manifest_json()`` standalone loading, static archive
   linking, and zero Python/``loopy``/OpenCL dynamic dependencies.
4. Standalone native executable builds via :func:`build_binary` (string & Path
   drivers, execution verification, failure reporting).
5. Freestanding WebAssembly bundles (``target="wasm"``: ``.wasm.c``, validated
   ``.wat``, optional ``.wasm``, WASM arena helpers).
6. S2 soundness refusal + ``waive`` tracking, Proof L3 C99 readback refusal on
   tampered kernels, strict readback vs honest pragma-annotated evidence labels,
   and live L2 Lean ``certify=True`` (when ``lean`` is installed).
7. Zero-``malloc`` fixed-capacity C arena (``loopty_arena_t``) cap & alignment
   enforcement.
8. Manifest SHA-256 integrity verification and tamper detection.
"""

from __future__ import annotations

import ast
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from lanky.prelude import Int, Real

import loopty
from loopty import Arr, Fin, Schedule, aot, kernel, reduce_sum
from loopty.backends import (
    BackendRegistry,
    LIRBackend,
    LoopyBackend,
    LoweringBackend,
    get_lowering_backend,
    list_lowering_backends,
    list_targets,
)
from loopty.backends.aot import (
    AOTBuildManifest,
    AOTCompilationError,
    AOTKernelSpec,
    AOTLibrary,
    AOTVerificationError,
    build_binary,
    build_library,
)
from loopty.ir.lir import (
    F64,
    I64,
    AddressSpace,
    LIRAlloc,
    LIRBinary,
    LIRConst,
    LIRFor,
    LIRKernel,
    LIRLoad,
    LIRParam,
    LIRStore,
    LIRVar,
)
from loopty.math import sqrt
from loopty.verify.decided import UndecidedBuild, waive

REPO_ROOT = Path(__file__).resolve().parents[1]
REPO_SRC = REPO_ROOT / "src"


# ---------------------------------------------------------------------------
# Reference Checked Kernels
# ---------------------------------------------------------------------------


@kernel
def _k_scale(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):  # noqa: F821
    for i in y.dom:
        y[i] = 2.5 * x[i] + 1.0


@kernel
def _k_stencil_3d(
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
def _k_p2p(
    tx: Arr[Fin[nt], Real],  # noqa: F821
    ty: Arr[Fin[nt], Real],  # noqa: F821
    tz: Arr[Fin[nt], Real],  # noqa: F821
    sx: Arr[Fin[ns], Real],  # noqa: F821
    sy: Arr[Fin[ns], Real],  # noqa: F821
    sz: Arr[Fin[ns], Real],  # noqa: F821
    q: Arr[Fin[ns], Real],  # noqa: F821
    eps2: Real,
    pot: Arr[Fin[nt], Real],  # noqa: F821
):
    for i in pot.dom:
        pot[i] = reduce_sum(
            q[j]
            / sqrt(
                (tx[i] - sx[j]) * (tx[i] - sx[j])
                + (ty[i] - sy[j]) * (ty[i] - sy[j])
                + (tz[i] - sz[j]) * (tz[i] - sz[j])
                + eps2
            )
            for j in sx.dom
        )


@kernel(non_polyhedral=True)
def _k_gather_undecided(
    idx: Arr[Fin[n], Int],  # noqa: F821
    x: Arr[Fin[m], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    for i in y.dom:
        y[i] = x[idx[i]]


GATHER_READ_FACT = "in-bounds:_k_gather_undecided:S0:read:x[idx[i]]"


def _make_lir_axpy(name: str = "axpy_lir") -> LIRKernel:
    n_var = LIRVar("n", I64)
    i_var = LIRVar("i", I64)
    return LIRKernel(
        name=name,
        params=(
            LIRParam("x", F64, shape=(n_var,), readonly=True),
            LIRParam("y", F64, shape=(n_var,), readonly=False),
            LIRParam("alpha", F64),
            LIRParam("n", I64),
        ),
        body=(
            LIRFor(
                "i",
                LIRConst(0, I64),
                n_var,
                body=(
                    LIRStore(
                        "y",
                        (i_var,),
                        LIRBinary(
                            "+",
                            LIRBinary(
                                "*",
                                LIRVar("alpha", F64),
                                LIRLoad("x", (i_var,), F64),
                                F64,
                            ),
                            LIRLoad("y", (i_var,), F64),
                            F64,
                        ),
                    ),
                ),
            ),
        ),
    )


def _make_lir_floordiv_kernel(name: str) -> LIRKernel:
    n_var = LIRVar("n", I64)
    i_var = LIRVar("i", I64)
    half_idx = LIRBinary("//", i_var, LIRConst(2, I64), I64)
    return LIRKernel(
        name=name,
        params=(
            LIRParam("x", F64, shape=(n_var,), readonly=True),
            LIRParam("y", F64, shape=(n_var,), readonly=False),
            LIRParam("n", I64),
        ),
        body=(
            LIRFor(
                "i",
                LIRConst(0, I64),
                n_var,
                body=(LIRStore("y", (i_var,), LIRLoad("x", (half_idx,), F64)),),
            ),
        ),
    )


# ---------------------------------------------------------------------------
# 1. Zero-Loopy AST & Subprocess Isolation + Lazy Export Checks
# ---------------------------------------------------------------------------


class TestZeroLoopyAndLazyExports:
    @pytest.mark.parametrize(
        "rel_path",
        ["loopty/backends/aot", "loopty/ir/lir.py", "loopty/backends/lir_lower.py"],
    )
    def test_ast_zero_loopy_imports(self, rel_path: str) -> None:
        target = REPO_SRC / rel_path
        paths = sorted(target.rglob("*.py")) if target.is_dir() else [target]
        assert paths, f"No Python files found for {rel_path}"
        found: list[str] = []
        for path in paths:
            tree = ast.parse(path.read_text(encoding="utf-8"))
            label = path.relative_to(REPO_SRC).as_posix()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name == "loopy" or alias.name.startswith("loopy."):
                            found.append(f"{label}:{node.lineno}: import {alias.name}")
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    if mod == "loopy" or mod.startswith("loopy."):
                        found.append(
                            f"{label}:{node.lineno}: from {mod} import ..."
                        )
        assert not found, f"Forbidden loopy import(s) in {rel_path}: {found}"

    def test_lazy_exports_from_loopty_and_backends(self) -> None:
        assert loopty.aot is aot
        assert loopty.build_library is build_library
        assert loopty.build_binary is build_binary
        assert loopty.AOTLibrary is AOTLibrary
        assert loopty.AOTKernelSpec is AOTKernelSpec
        assert loopty.AOTBuildManifest is AOTBuildManifest
        assert loopty.backends.aot is aot
        assert loopty.backends.build_library is build_library
        assert loopty.backends.build_binary is build_binary

    def test_subprocess_full_aot_c_binary_wasm_with_loopy_blocked(
        self, tmp_path: Path
    ) -> None:
        probe = f"""
import sys
from pathlib import Path

class BlockLoopy:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "loopy" or fullname.startswith("loopy."):
            raise ImportError(f"blocked {{fullname}}")
        return None

sys.meta_path.insert(0, BlockLoopy())

import numpy as np
import loopty
from loopty import aot
from loopty.backends import list_lowering_backends, get_lowering_backend
from loopty.ir.lir import (
    F64,
    I64,
    LIRBinary,
    LIRConst,
    LIRFor,
    LIRKernel,
    LIRLoad,
    LIRParam,
    LIRStore,
    LIRVar,
)

assert list_lowering_backends() == ("lir", "loopy")
assert get_lowering_backend("lir").is_available()[0] is True
assert "loopy" not in sys.modules

n = LIRVar("n", I64)
i = LIRVar("i", I64)
k = LIRKernel(
    name="axpy_iso",
    params=(
        LIRParam("x", F64, shape=(n,), readonly=True),
        LIRParam("y", F64, shape=(n,), readonly=False),
        LIRParam("a", F64),
        LIRParam("n", I64),
    ),
    body=(
        LIRFor(
            "i", LIRConst(0, I64), n,
            body=(
                LIRStore(
                    "y", (i,),
                    LIRBinary(
                        "+",
                        LIRBinary("*", LIRVar("a", F64), LIRLoad("x", (i,), F64), F64),
                        LIRLoad("y", (i,), F64),
                        F64,
                    ),
                ),
            ),
        ),
    ),
)

root = Path({str(tmp_path)!r})
lib_art = aot.build_library([k], root / "lib", name="iso_lib", arena_bytes=4096)
lib_art.verify_integrity()
lib = lib_art.load(verify_sha256=True)
x = np.arange(12, dtype=np.float64)
y = np.ones(12, dtype=np.float64)
lib.axpy_iso(x=x, y=y, a=3.0)
np.testing.assert_allclose(y, 3.0 * x + 1.0, atol=1e-13, rtol=1e-13)

driver = '''
#include <stdio.h>
#include "iso_bin.h"
int main(void) {{
    double x[4] = {{1, 2, 3, 4}};
    double y[4] = {{1, 1, 1, 1}};
    axpy_iso(x, y, 2.0, 4);
    printf("%.1f\\\\n", y[3]);
    return (y[3] == 9.0) ? 0 : 1;
}}
'''
bin_art = aot.build_binary([k], driver, root / "bin" / "iso_bin", verify_execution=True)
assert bin_art.execution_verified
assert "9.0" in bin_art.execution_output

wasm_art = aot.build_library(
    [k], root / "wasm", name="iso_wasm", target="wasm", arena_bytes=4096
)
wasm_art.verify_integrity()
assert wasm_art.wat_path is not None and wasm_art.wat_path.is_file()

assert "loopy" not in sys.modules
"""
        proc = subprocess.run(
            [sys.executable, "-c", probe],
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


# ---------------------------------------------------------------------------
# 2. Peer Lowering Backends on BackendRegistry
# ---------------------------------------------------------------------------


class TestPeerLoweringBackends:
    def test_registry_exposes_lir_and_loopy_peer_backends(self) -> None:
        # Target list stays untouched and backward-compatible.
        assert list_targets() == ("c", "c-source", "cuda", "opencl", "wasm")
        assert list_lowering_backends() == ("lir", "loopy")

        lir = get_lowering_backend("lir")
        loopy_be = get_lowering_backend("loopy")
        assert isinstance(lir, LIRBackend)
        assert isinstance(lir, LoweringBackend)
        assert isinstance(loopy_be, LoopyBackend)
        assert isinstance(loopy_be, LoweringBackend)

        assert lir.zero_loopy is True
        assert lir.supports_aot is True
        assert {"c", "wasm", "opencl", "cuda"}.issubset(lir.supported_targets)
        assert lir.is_available()[0] is True

        assert loopy_be.zero_loopy is False
        assert loopy_be.supports_aot is False
        assert {"c", "opencl", "cuda"}.issubset(loopy_be.supported_targets)

        # Direct LIRBackend emission without loopy
        c_code = lir.emit(_make_lir_axpy("peer_axpy"), target="c")
        assert "void peer_axpy(" in c_code

    def test_custom_lowering_backend_registration(self) -> None:
        class DummyLowering:
            name = "dummy"
            supported_targets = frozenset({"c"})
            zero_loopy = True
            supports_aot = False
            description = "Dummy lowering backend"

            def is_available(self) -> tuple[bool, str]:
                return True, "ok"

            def emit(self, schedule: Any, *, target: str = "c", **kwargs: Any) -> str:
                return f"/* dummy {target} */"

        reg = BackendRegistry(load_builtins=True, entry_point_group=None)
        assert reg.lowering_backends() == ("lir", "loopy")
        reg.register_lowering_backend(DummyLowering())
        assert reg.lowering_backends() == ("dummy", "lir", "loopy")
        assert reg.has_lowering_backend("dummy")
        assert (
            reg.get_lowering_backend("dummy").emit(None, target="c") == "/* dummy c */"
        )
        with pytest.raises(ValueError, match="already registered"):
            reg.register_lowering_backend(DummyLowering())
        with pytest.raises(KeyError, match="unknown lowering backend"):
            reg.get_lowering_backend("nonexistent")


# ---------------------------------------------------------------------------
# 3. Multi-Kernel Library Build (.so, .a, .h, manifest.json) & Parity
# ---------------------------------------------------------------------------


class TestMultiKernelAOTLibrary:
    def test_multi_kernel_so_a_h_parity_and_standalone_load(
        self, tmp_path: Path
    ) -> None:
        sched_stencil = (
            Schedule(_k_stencil_3d, strict_soundness=True)
            .tile(_k_stencil_3d.z, _k_stencil_3d.y, 4, 4)
            .interchange(
                _k_stencil_3d.z.outer,
                _k_stencil_3d.y.outer,
                _k_stencil_3d.y.inner,
                _k_stencil_3d.z.inner,
                _k_stencil_3d.x,
            )
            .simd(_k_stencil_3d.x)
            .parallel(_k_stencil_3d.z.outer)
        )
        sched_gemm = (
            Schedule(_k_gemm, strict_soundness=True)
            .tile_sums(_k_gemm.j, 8)
            .parallel(_k_gemm.i)
        )
        sched_p2p = (
            Schedule(_k_p2p, strict_soundness=True)
            .split(_k_p2p.i, 4)
            .parallel(_k_p2p.i.outer)
        )

        art = build_library(
            {
                "stencil_op": sched_stencil,
                "gemm_op": sched_gemm,
                "p2p_op": sched_p2p,
            },
            tmp_path / "bundle",
            name="fmm_demo",
            openmp=True,
            opt_level=3,
            march_native=False,
            arena_bytes=16384,
            verify_readback=True,
        )
        art.verify_integrity()
        assert art.header_path is not None and art.header_path.is_file()
        assert art.source_path is not None and art.source_path.is_file()
        assert art.shared_lib_path is not None and art.shared_lib_path.is_file()
        assert art.static_lib_path is not None and art.static_lib_path.is_file()
        assert art.manifest_path.is_file()

        # Verify zero malloc/calloc/free in generated C translation unit.
        c_text = art.source_path.read_text(encoding="utf-8")
        assert "malloc(" not in c_text
        assert "calloc(" not in c_text
        assert "free(" not in c_text
        assert "loopty_aot_manifest_json" in c_text

        # Load with SHA-256 verification and verify < 1e-12 parity on all 3 kernels.
        lib = art.load(verify_sha256=True)
        assert lib.kernel_names == ("stencil_op", "gemm_op", "p2p_op")

        rng = np.random.default_rng(7)
        u = rng.standard_normal((8, 9, 10))
        out = np.empty((6, 7, 8))
        lib.stencil_op(u=u, out=out)
        ref_s = 0.5 * u[1:-1, 1:-1, 1:-1] + 0.08333333333333333 * (
            u[:-2, 1:-1, 1:-1]
            + u[2:, 1:-1, 1:-1]
            + u[1:-1, :-2, 1:-1]
            + u[1:-1, 2:, 1:-1]
            + u[1:-1, 1:-1, :-2]
            + u[1:-1, 1:-1, 2:]
        )
        np.testing.assert_allclose(out, ref_s, rtol=1e-12, atol=1e-12)

        a = rng.standard_normal((13, 17))
        b = rng.standard_normal((17, 19))
        c = np.empty((13, 19))
        lib.gemm_op(a=a, b=b, c=c)
        np.testing.assert_allclose(c, a @ b, rtol=1e-12, atol=1e-12)

        tx, ty, tz = rng.standard_normal((3, 11))
        sx, sy, sz, q = rng.standard_normal((4, 15))
        pot = np.empty(11)
        lib.p2p_op(
            tx=tx, ty=ty, tz=tz, sx=sx, sy=sy, sz=sz, q=q, eps2=0.2, pot=pot
        )
        dx = tx[:, None] - sx[None, :]
        dy = ty[:, None] - sy[None, :]
        dz = tz[:, None] - sz[None, :]
        ref_p = np.sum(q[None, :] / np.sqrt(dx * dx + dy * dy + dz * dz + 0.2), axis=1)
        np.testing.assert_allclose(pot, ref_p, rtol=1e-12, atol=1e-12)

        # Copy ONLY the .so to an isolated dir (no manifest.json!) -> loads via
        # embedded loopty_aot_manifest_json() symbol with 0 ms codegen!
        solo_dir = tmp_path / "solo"
        solo_dir.mkdir()
        solo_so = solo_dir / art.shared_lib_path.name
        shutil.copy2(art.shared_lib_path, solo_so)
        t0 = time.perf_counter()
        solo_lib = AOTLibrary.load(solo_so)
        load_ms = (time.perf_counter() - t0) * 1000.0
        assert solo_lib.kernel_names == ("stencil_op", "gemm_op", "p2p_op")
        assert load_ms < 50.0  # typically < 1 ms; generous ceiling for loaded CI
        c2 = np.empty((13, 19))
        solo_lib.gemm_op(a=a, b=b, c=c2)
        np.testing.assert_allclose(c2, a @ b, rtol=1e-12, atol=1e-12)

        # Check zero Python/loopy/OpenCL dynamic dependencies on Linux.
        if sys.platform.startswith("linux") and shutil.which("ldd"):
            ldd = subprocess.run(
                ["ldd", str(art.shared_lib_path)],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.lower()
            for forbidden in ("libpython", "libloopy", "libisl", "libopencl"):
                assert forbidden not in ldd

        # Verify libfmm_demo.a links cleanly into a standalone C executable!
        from loopty.backends.native_c import find_c_compiler

        cc = find_c_compiler()
        assert cc is not None
        static_main = tmp_path / "static_main.c"
        static_exe = tmp_path / "static_exe"
        static_main.write_text(
            '#include "fmm_demo.h"\n'
            "int main(void) {\n"
            "    double a[4] = {1,2,3,4}, b[4] = {1,0,0,1}, c[4] = {0};\n"
            "    gemm_op(a, b, c, 2, 2, 2);\n"
            "    return (c[0] == 1.0 && c[3] == 4.0) ? 0 : 1;\n"
            "}\n",
            encoding="utf-8",
        )
        cmd = [
            cc,
            "-std=c99",
            f"-I{art.output_dir}",
            *(["-fopenmp"] if art.manifest.openmp else []),
            str(static_main),
            str(art.static_lib_path),
            "-o",
            str(static_exe),
            "-lm",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert res.returncode == 0, res.stderr
        run = subprocess.run([str(static_exe)], check=False)
        assert run.returncode == 0

    def test_helper_deduplication_across_multiple_kernels(self, tmp_path: Path) -> None:
        k1 = _make_lir_floordiv_kernel("half_a")
        k2 = _make_lir_floordiv_kernel("half_b")
        art = build_library(
            [k1, k2],
            tmp_path,
            name="dedup_helpers",
            openmp=False,
            simd=False,
            unroll_pragmas=False,
        )
        c_text = art.source_path.read_text(encoding="utf-8")  # type: ignore[union-attr]
        assert c_text.count("static inline int64_t loopty_floordiv_i64(") == 1
        lib = art.load(verify_sha256=True)
        x = np.arange(10, dtype=np.float64)
        y1 = np.empty(10, dtype=np.float64)
        y2 = np.empty(10, dtype=np.float64)
        lib.half_a(x=x, y=y1)
        lib.half_b(x=x, y=y2)
        expected = x[np.arange(10) // 2]
        np.testing.assert_array_equal(y1, expected)
        np.testing.assert_array_equal(y2, expected)


# ---------------------------------------------------------------------------
# 4. Standalone Native Executable Builder (build_binary)
# ---------------------------------------------------------------------------


class TestBuildBinary:
    def test_build_binary_from_string_and_path(self, tmp_path: Path) -> None:
        sched = Schedule(_k_scale, strict_soundness=True)
        driver_c = """
#include <math.h>
#include <stdio.h>
#include "scale_cli.h"

int main(void) {
    loopty_arena_t arena;
    loopty_arena_init_static(&arena);
    double *x = (double *)loopty_arena_alloc(&arena, 8 * sizeof(double), 64);
    double *y = (double *)loopty_arena_alloc(&arena, 8 * sizeof(double), 64);
    if (!x || !y) return 2;
    for (int i = 0; i < 8; ++i) x[i] = (double)i;
    _k_scale(x, y, 8);
    printf("y7=%.2f peak=%zu\\n", y[7], loopty_arena_peak(&arena));
    return fabs(y[7] - 18.5) < 1e-12 ? 0 : 1;
}
"""
        art = build_binary(
            [sched],
            driver_c,
            tmp_path / "scale_cli",
            openmp=False,
            simd=False,
            unroll_pragmas=False,
            arena_bytes=2048,
            verify_execution=True,
        )
        art.verify_integrity()
        assert art.binary_path is not None and art.binary_path.is_file()
        assert art.execution_verified is True
        assert "y7=18.50" in art.execution_output
        assert "readback-checked" in art.manifest.kernels[0].evidence_labels

        # Also test passing a Path to a driver file.
        driver_file = tmp_path / "driver.c"
        driver_file.write_text(driver_c, encoding="utf-8")
        art2 = build_binary(
            [sched],
            driver_file,
            tmp_path / "sub" / "scale_cli",
            openmp=False,
            simd=False,
            unroll_pragmas=False,
            arena_bytes=2048,
            verify_execution=True,
        )
        assert art2.execution_verified is True
        assert "y7=18.50" in art2.execution_output

    def test_build_binary_fails_when_execution_exits_nonzero(
        self, tmp_path: Path
    ) -> None:
        bad_driver = """
#include "fail_cli.h"
int main(void) { return 42; }
"""
        with pytest.raises(AOTCompilationError, match="exited with code 42"):
            build_binary(
                [_make_lir_axpy()],
                bad_driver,
                tmp_path / "fail_cli",
                openmp=False,
                verify_execution=True,
            )


# ---------------------------------------------------------------------------
# 5. WebAssembly AOT Bundle (target="wasm")
# ---------------------------------------------------------------------------


class TestWasmAOTBundle:
    def test_multi_kernel_wasm_bundle_wat_and_c(self, tmp_path: Path) -> None:
        k1 = _make_lir_axpy("axpy_w")
        k2 = _make_lir_floordiv_kernel("half_w")
        art = build_library(
            [k1, k2],
            tmp_path / "wasm_out",
            name="bundle_w",
            target="wasm",
            arena_bytes=65536,
            verify_readback=True,
        )
        art.verify_integrity()
        assert art.wasm_c_path is not None and art.wasm_c_path.is_file()
        assert art.wat_path is not None and art.wat_path.is_file()

        wasm_c = art.wasm_c_path.read_text(encoding="utf-8")
        assert 'export_name("axpy_w")' in wasm_c
        assert 'export_name("half_w")' in wasm_c
        assert 'export_name("loopty_arena_alloc")' in wasm_c

        wat = art.wat_path.read_text(encoding="utf-8")
        assert '(export "axpy_w")' in wat
        assert '(export "half_w")' in wat
        assert '(memory (export "memory") 1)' in wat

        # Honest evidence labels: WASM target records plain C99 projection checked,
        # never mislabeling WASM itself as C99-readback-checked.
        for ke in art.manifest.kernels:
            assert ke.readback_verdict == "not read back"
            assert ke.plain_c99_readback_verdict == "accepted"
            assert ke.plain_c99_readback_label == "readback-checked"

    def test_wasm_bundle_gracefully_handles_wat_unsupported_local_array(
        self, tmp_path: Path
    ) -> None:
        n_var = LIRVar("n", I64)
        i_var = LIRVar("i", I64)
        k_local = LIRKernel(
            name="with_local_buf",
            params=(
                LIRParam("x", F64, shape=(n_var,), readonly=True),
                LIRParam("y", F64, shape=(n_var,), readonly=False),
                LIRParam("n", I64),
            ),
            body=(
                LIRAlloc("tmp", F64, shape=(LIRConst(4, I64),)),
                LIRStore(
                    "tmp",
                    (LIRConst(0, I64),),
                    LIRConst(1.0, F64),
                    address_space=AddressSpace.PRIVATE,
                ),
                LIRFor(
                    "i",
                    LIRConst(0, I64),
                    n_var,
                    body=(
                        LIRStore(
                            "y",
                            (i_var,),
                            LIRBinary(
                                "+",
                                LIRLoad("x", (i_var,), F64),
                                LIRLoad(
                                    "tmp",
                                    (LIRConst(0, I64),),
                                    F64,
                                    address_space=AddressSpace.PRIVATE,
                                ),
                                F64,
                            ),
                        ),
                    ),
                ),
            ),
        )
        art = build_library(
            [k_local],
            tmp_path / "wasm_local",
            name="local_w",
            target="wasm",
        )
        art.verify_integrity()
        assert art.wasm_c_path is not None and art.wasm_c_path.is_file()
        assert art.wat_path is None


# ---------------------------------------------------------------------------
# 6. Soundness Gates, Tamper Refusal, and Live L2 Lean Certification
# ---------------------------------------------------------------------------


class TestSoundnessReadbackAndCertification:
    def test_s2_strict_soundness_refuses_undecided_and_accepts_waiver(
        self, tmp_path: Path
    ) -> None:
        sched = Schedule(_k_gather_undecided, strict_soundness=True)
        with pytest.raises(UndecidedBuild):
            build_library([sched], tmp_path / "refused", name="refused_lib")

        # Explicit waiver records the waived fact in manifest.json.
        with waive(GATHER_READ_FACT, reason="idx bounded by caller contract"):
            art = build_library(
                [sched],
                tmp_path / "waived",
                name="waived_lib",
                openmp=False,
                simd=False,
                unroll_pragmas=False,
            )
        assert GATHER_READ_FACT in art.manifest.kernels[0].s2_waived_facts
        assert art.manifest.kernels[0].isl_refuted_count == 0

    def test_l3_readback_refuses_tampered_c_source(self, tmp_path: Path) -> None:
        k = _make_lir_axpy("tampered_axpy")
        tampered_c = """
#include <limits.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>

void tampered_axpy(
    const double *__restrict__ x,
    double *__restrict__ y,
    double alpha,
    int64_t n
) {
    for (int64_t i = 0LL; i < n; i += 1LL) {
        y[i] = ((alpha * x[i]) - y[i]);
    }
}
"""
        spec = AOTKernelSpec(source=k, c_source_override=tampered_c)
        with pytest.raises(AOTVerificationError, match="readback refused"):
            build_library(
                [spec],
                tmp_path / "tampered",
                name="tampered_lib",
                verify_readback=True,
            )

    def test_strict_readback_vs_honest_pragma_labels(self, tmp_path: Path) -> None:
        sched = (
            Schedule(_k_scale, strict_soundness=True)
            .split(_k_scale.i, 8)
            .parallel(_k_scale.i.outer)
        )
        # Strict readback refuses pragma-annotated OpenMP C99 honestly.
        with pytest.raises(AOTVerificationError, match="Strict Proof L3"):
            build_library(
                [sched],
                tmp_path / "strict_omp",
                name="strict_omp",
                openmp=True,
                verify_readback="strict",
            )

        # Default readback records honest "not read back" for OpenMP C99 while
        # verifying plain sequential C99 projection.
        art_omp = build_library(
            [sched],
            tmp_path / "honest_omp",
            name="honest_omp",
            openmp=True,
            verify_readback=True,
        )
        ke_omp = art_omp.manifest.kernels[0]
        assert ke_omp.readback_verdict == "not read back"
        assert "readback-checked" not in ke_omp.evidence_labels
        assert "Lean-proved" not in ke_omp.evidence_labels
        assert ke_omp.plain_c99_readback_verdict == "accepted"

        # Plain sequential C99 passes strict readback and earns "readback-checked".
        art_plain = build_library(
            [sched],
            tmp_path / "plain_strict",
            name="plain_strict",
            openmp=False,
            simd=False,
            unroll_pragmas=False,
            verify_readback="strict",
        )
        ke_plain = art_plain.manifest.kernels[0]
        assert ke_plain.readback_verdict == "accepted"
        assert "readback-checked" in ke_plain.evidence_labels
        assert "ISL-decided" in ke_plain.evidence_labels
        assert "0 refuted" in ke_plain.evidence_labels

    @pytest.mark.lean
    @pytest.mark.skipif(
        shutil.which("lean") is None or bool(os.environ.get("LANKY_LEAN_DISABLE")),
        reason="lean unavailable or disabled (LANKY_LEAN_DISABLE)",
    )
    def test_live_l2_lean_certify_records_lean_proved_label(
        self, tmp_path: Path
    ) -> None:
        sched = Schedule(_k_scale, strict_soundness=True).split(_k_scale.i, 8)
        art = build_library(
            [sched],
            tmp_path / "lean_cert",
            name="lean_cert_lib",
            openmp=False,
            simd=False,
            unroll_pragmas=False,
            certify=True,
            verify_readback="strict",
        )
        ke = art.manifest.kernels[0]
        assert ke.lean_certified is True
        assert ke.lean_evidence_label == "Lean-proved"
        assert "Lean-proved" in ke.evidence_labels
        assert "readback-checked" in ke.evidence_labels


# ---------------------------------------------------------------------------
# 7. Zero-Malloc C Arena Cap Enforcement & Manifest SHA-256 Verification
# ---------------------------------------------------------------------------


class TestArenaAndManifestIntegrity:
    def test_arena_memory_cap_alignment_and_reset(self, tmp_path: Path) -> None:
        art = build_library(
            [_make_lir_axpy()],
            tmp_path / "arena_lib",
            name="arena_lib",
            openmp=False,
            arena_bytes=256,
        )
        lib = art.load(verify_sha256=True)

        # Test static zero-malloc arena backed by compiled 256-byte buffer.
        arena = lib.create_arena(use_static=True)
        assert arena.capacity == 256
        assert arena.used == 0
        assert arena.remaining == 256

        p1 = arena.alloc(64, alignment=64)
        assert p1 is not None and p1 % 64 == 0
        assert arena.used >= 64

        # Non-power-of-two alignment is refused safely.
        assert arena.alloc(16, alignment=24) is None

        # Allocation exceeding remaining capacity returns NULL without moving offset.
        used_before = arena.used
        assert arena.alloc(257, alignment=16) is None
        assert arena.used == used_before

        peak = arena.peak
        assert peak >= 64
        arena.reset()
        assert arena.used == 0
        assert arena.remaining == 256
        assert arena.peak == peak

        # Caller-backed arena with custom byte cap.
        custom = lib.create_arena(capacity_bytes=128)
        assert custom.capacity == 128
        assert custom.alloc(128, alignment=1) is not None
        assert custom.alloc(1, alignment=1) is None

    def test_manifest_sha256_detects_artifact_tampering(self, tmp_path: Path) -> None:
        art = build_library(
            [_make_lir_axpy()],
            tmp_path / "sha_lib",
            name="sha_lib",
            openmp=False,
        )
        art.verify_integrity()

        # Tamper with emitted header -> verify_integrity refuses!
        assert art.header_path is not None
        art.header_path.write_text(
            art.header_path.read_text(encoding="utf-8") + "\n/* tampered */\n",
            encoding="utf-8",
        )
        with pytest.raises(AOTVerificationError, match="SHA-256 mismatch"):
            art.verify_integrity()

        # Tamper with shared library -> AOTLibrary.load(verify_sha256=True) refuses!
        assert art.shared_lib_path is not None
        raw = art.shared_lib_path.read_bytes()
        art.shared_lib_path.write_bytes(raw + b"\x00")
        with pytest.raises(AOTVerificationError, match="SHA-256 mismatch"):
            AOTLibrary.load(art.shared_lib_path, verify_sha256=True)

        # Manifest JSON round-trip preserves all kernel evidence.
        manifest_text = art.manifest_path.read_text(encoding="utf-8")
        rt = AOTBuildManifest.from_json(manifest_text)
        assert rt.name == "sha_lib"
        assert rt.zero_loopy is True
        assert rt.zero_python_runtime is True
        assert json.loads(manifest_text)["kernels"][0]["name"] == "axpy_lir"


# ---------------------------------------------------------------------------
# 8. End-to-End Demo Script Smoke Verification
# ---------------------------------------------------------------------------


def test_end_to_end_demo_script(tmp_path: Path) -> None:
    import importlib.util

    demo_path = REPO_ROOT / "examples" / "aot_self_contained_demo.py"
    spec = importlib.util.spec_from_file_location("aot_self_contained_demo", demo_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    summary = mod.run_demo(tmp_path / "demo")
    assert summary["loaded_kernels"] == [
        "stencil_3d_7pt",
        "gemm_4x12",
        "p2p_laplace_3d",
    ]
    assert summary["max_abs_err"]["stencil_3d_7pt"] < 1e-12
    assert summary["max_abs_err"]["gemm_4x12"] < 1e-12
    assert summary["max_abs_err"]["p2p_laplace_3d"] < 1e-12
    assert "CLI OK" in summary["binary_output"]
    assert summary["wasm_wat"] is not None
