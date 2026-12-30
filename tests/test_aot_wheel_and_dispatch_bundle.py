# SPDX-License-Identifier: MIT
"""Comprehensive tests for ``loopty.aot.wheel`` and ``loopty.DispatchBundle``.

Covers:
1. ``loopty.aot.wheel``:
   - Multi-ISA AOT compilation (``WheelAOTBundleSpec`` & ``StageBundle`` with
     ``@loopty.foreign`` / ``AOTExternalCModule``) -> deterministic SHA-256
     ``manifest.json`` with honest evidence provenance and zero private paths.
   - Cold ``load_wheel_aot_bundle`` ``dlopen`` timing (``< 20 ms``) with
     **zero compiler invocation** (verified via monkeypatched ``subprocess.run``)
     and numerical parity (including ``size == 0``, odd tails, ``NaN`` outputs).
   - CPUID ISA fallback selection (``x86_64_avx512 -> x86_64_avx2 -> generic``,
     ``aarch64_dotprod -> aarch64_neon -> generic``) and ``isa_override``.
   - Fail-closed SHA-256 tamper rejection (modified ``.so``, missing ``.so``,
     malformed ``manifest.json``) — never silently falls back on tamper.
   - Editable/source install ``fallback_builder`` with on-disk caching (0 ``cc``
     on warm reload).
   - Package-object / dotted-name resource loading, Hatchling & setuptools build
     hooks (``hatch_hook``, ``make_hatch_build_hook``, ``run_build_ext_aot``),
     and CLI subcommand ``loopty aot-wheel-build``.
   - Fresh-subprocess zero-``loopy`` build & load isolation and lazy imports.
2. ``loopty.DispatchBundle``:
   - Lazy ``(dtype, *const_args)`` specialization across ``float32``, ``float64``,
     and ``complex128`` with ``Const[...]`` parameters and ``schedule_factory``.
   - Unified ``CallPlan`` shape, dtype, writability, and overlapping/aliased
     buffer checks (both native C ``CallPlan`` and non-C ``_UnifiedTargetGuard``).
   - ``bind()`` reusable zero-allocation fast-path parity, same-layout swap, and
     ``.replace()``.
   - Multi-target fallback order, thread-safe concurrent compile deduplication,
     bounded LRU eviction, and ``.clear_cache()`` / ``.stats()`` introspection.
   - ``weakref`` zero-leak verification on both ``__call__`` and ``bind()``
     bound user arrays.
"""

from __future__ import annotations

import concurrent.futures
import gc
import json
import subprocess
import sys
import time
import types
import weakref
from pathlib import Path

import numpy as np
import pytest
from loopty.aot.wheel import (
    AOTBundle,
    LoadedWheelAOTBundle,
    WheelAOTManifest,
    build_wheel_aot_artifacts,
    default_wheel_isa_targets,
    hatch_hook,
    load_wheel_aot_bundle,
    make_hatch_build_hook,
    run_build_ext_aot,
    select_wheel_isa,
)

import loopty
from loopty import (
    Arr,
    Const,
    DispatchBundle,
    DType,
    Fin,
    Int,
    Real,
    Schedule,
    StageBundle,
    dims,
    foreign,
    kernel,
    stage,
)
from loopty.backends.aot import (
    AOTError,
    AOTExternalCFunc,
    AOTExternalCModule,
    AOTVerificationError,
)
from loopty.backends.c_isa_simd import HostCIsa

REPO_ROOT = Path(__file__).resolve().parents[1]
REPO_SRC = REPO_ROOT / "src"


# ---------------------------------------------------------------------------
# Reference Kernels & Helpers
# ---------------------------------------------------------------------------

(n,) = dims("n")
T_GENERIC = DType("T", default=Real, kind="real_or_complex")


@kernel
def _k_affine(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]) -> None:
    for i in Fin[n]:
        y[i] = 2.5 * x[i] + 1.25


@kernel
def _k_axpy_generic(
    x: Arr[Fin[n], T_GENERIC],
    y: Arr[Fin[n], T_GENERIC],
    factor: Const[int] = 2,
) -> None:
    for i in Fin[n]:
        y[i] = factor * x[i] + 1.0


def _make_ext_scale_module() -> AOTExternalCModule:
    c_src = r"""
void wheel_ext_scale(int64_t n, double alpha, const double *x, double *out) {
    for (int64_t i = 0; i < n; ++i) {
        out[i] = alpha * x[i] - 0.5;
    }
}
"""
    fn = AOTExternalCFunc(
        name="wheel_ext_scale",
        arg_names=("n", "alpha", "x", "out"),
        arg_dtypes=("i64", "f64", "const f64*", "f64*"),
    )
    return AOTExternalCModule(
        name="wheel_ext_mod",
        c_source=c_src,
        functions=(fn,),
    )


# ---------------------------------------------------------------------------
# 1. Deliverable A: loopty.aot.wheel
# ---------------------------------------------------------------------------


class TestWheelAOTBuildAndLoad:
    def test_build_manifest_zero_cc_cold_dlopen_and_parity(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Real compile -> SHA-256 manifest -> <20ms dlopen with ZERO cc."""
        out_dir = tmp_path / "wheel_aot"
        ext_mod = _make_ext_scale_module()
        spec = AOTBundle(
            name="demo_ops",
            kernels={"affine": Schedule(_k_affine)},
            external_modules=(ext_mod,),
            openmp=False,
            verify_readback=True,
            arena_bytes=4096,
        )

        # Pick generic + AVX2 if supported on this host compiler.
        avail_isas = default_wheel_isa_targets()
        build_isas = tuple(
            isa for isa in ("generic", "x86_64_avx2") if isa in avail_isas
        ) or ("generic",)

        manifest = build_wheel_aot_artifacts([spec], out_dir, isa_targets=build_isas)
        assert isinstance(manifest, WheelAOTManifest)
        assert manifest.schema_version == "1.0"
        assert manifest.loopty_version == loopty.__version__
        assert manifest.bundle_names == ("demo_ops",)

        manifest_path = out_dir / "manifest.json"
        assert manifest_path.is_file()
        raw_json = manifest_path.read_text(encoding="utf-8")
        # Round-trip determinism and zero private paths.
        parsed = WheelAOTManifest.from_json(raw_json)
        assert parsed.to_json() == manifest.to_json()
        assert str(tmp_path) not in raw_json

        rec = parsed.get_bundle("demo_ops")
        assert set(rec.isa_artifacts) == set(build_isas)
        assert "ISL-decided" in rec.evidence_summary
        assert "readback-checked" in rec.evidence_summary
        assert "external-c-unverified" in rec.evidence_summary
        assert len(rec.kernels) == 1
        assert "affine(" in rec.kernels[0].c_signature
        for isa_name, art in rec.isa_artifacts.items():
            assert art.filename.startswith(f"demo_ops_{isa_name}.")
            assert len(art.sha256) == 64
            assert (out_dir / art.filename).is_file()

        # Verify ZERO compiler invocation on cold load!
        def _forbid_subprocess(*args: object, **kwargs: object) -> None:
            raise AssertionError(
                f"subprocess.run must not be called on wheel load: {args}"
            )

        monkeypatch.setattr(subprocess, "run", _forbid_subprocess)

        t0 = time.perf_counter()
        loaded = load_wheel_aot_bundle(out_dir, "demo_ops", verify_sha256=True)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        assert isinstance(loaded, LoadedWheelAOTBundle)
        assert loaded.from_wheel is True
        assert loaded.sha256_verified is True
        assert loaded.selected_isa in build_isas
        assert elapsed_ms < 20.0, (
            f"cold wheel dlopen took {elapsed_ms:.2f} ms (>= 20 ms)"
        )
        assert loaded.load_time_ms < 20.0

        # Numerical parity including odd tails, size==0, NaN-initialized outputs,
        # external C function, and static arena.
        for size in (0, 1, 17, 64):
            x = np.linspace(-2.0, 3.0, size, dtype=np.float64)
            y = np.full(size, np.nan, dtype=np.float64)
            loaded.affine(x, y)
            np.testing.assert_allclose(y, 2.5 * x + 1.25, rtol=1e-13, atol=1e-13)

            y_ext = np.full(size, np.nan, dtype=np.float64)
            loaded.wheel_ext_scale(size, 3.0, x, y_ext)
            np.testing.assert_allclose(y_ext, 3.0 * x - 0.5, rtol=1e-13, atol=1e-13)

        arena = loaded.create_arena(use_static=True)
        assert arena.capacity == 4096
        assert arena.alloc(128, 16) is not None
        arena.reset()
        assert arena.used == 0

    def test_stage_bundle_with_foreign_ffi_evidence(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """StageBundle with @foreign builds into wheel .so with FFI evidence."""
        ext_mod = _make_ext_scale_module()

        @foreign(
            symbol="wheel_ext_scale",
            library=ext_mod,
            reads=("x",),
            writes=("out",),
            thread_safe=True,
        )
        def ffi_scale(
            n: Int, alpha: Real, x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]
        ) -> None: ...

        @kernel(non_polyhedral=True)
        def stage_ffi_step(
            n: Int, alpha: Real, x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]
        ) -> None:
            ffi_scale(n, alpha, x, out)

        sb = StageBundle(
            {"affine": Schedule(_k_affine), "ffi_step": stage_ffi_step},
            name="fmm_stage",
            openmp=False,
        )
        out_dir = tmp_path / "stage_wheel"
        manifest = build_wheel_aot_artifacts([sb], out_dir, isa_targets=("generic",))
        rec = manifest.get_bundle("fmm_stage")
        assert "external-ffi-unverified" in rec.evidence_summary

        monkeypatch.setattr(
            subprocess,
            "run",
            lambda *a, **kw: (_ for _ in ()).throw(AssertionError("no cc on load")),
        )
        loaded = load_wheel_aot_bundle(out_dir, "fmm_stage", verify_sha256=True)
        x = np.linspace(0.0, 4.0, 19, dtype=np.float64)
        out1 = np.full_like(x, np.nan)
        out2 = np.full_like(x, np.nan)
        loaded.affine(x, out1)
        loaded.ffi_step(len(x), 2.0, x, out2)
        np.testing.assert_allclose(out1, 2.5 * x + 1.25, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(out2, 2.0 * x - 0.5, rtol=1e-13, atol=1e-13)

    def test_isa_dispatch_selection_and_fallback(self, tmp_path: Path) -> None:
        """CPUID ISA hierarchy: avx512 -> avx2 -> generic and arm64 neon."""
        avail_x86 = ("generic", "x86_64_avx2", "x86_64_avx512")
        h_avx512 = HostCIsa(
            arch="x86_64",
            avx2=True,
            fma=True,
            avx512f=True,
            avx512bw=True,
            avx512vl=True,
        )
        h_avx2 = HostCIsa(arch="x86_64", avx2=True, fma=True)
        h_legacy = HostCIsa(arch="x86_64", avx2=False, fma=False)
        h_arm_dp = HostCIsa(arch="aarch64", arm_neon=True, arm_dotprod=True)
        h_arm_neon = HostCIsa(arch="aarch64", arm_neon=True, arm_dotprod=False)

        assert select_wheel_isa(avail_x86, host_isa=h_avx512) == "x86_64_avx512"
        assert select_wheel_isa(avail_x86, host_isa=h_avx2) == "x86_64_avx2"
        assert select_wheel_isa(avail_x86, host_isa=h_legacy) == "generic"
        assert (
            select_wheel_isa(("generic", "x86_64_avx2"), host_isa=h_avx512)
            == "x86_64_avx2"
        )
        assert select_wheel_isa(("generic",), host_isa=h_avx512) == "generic"
        assert (
            select_wheel_isa(
                ("generic", "aarch64_neon", "aarch64_dotprod"), host_isa=h_arm_dp
            )
            == "aarch64_dotprod"
        )
        assert (
            select_wheel_isa(
                ("generic", "aarch64_neon", "aarch64_dotprod"), host_isa=h_arm_neon
            )
            == "aarch64_neon"
        )
        assert select_wheel_isa(avail_x86, isa_override="generic") == "generic"
        with pytest.raises(AOTError, match="ISA override"):
            select_wheel_isa(("generic",), isa_override="x86_64_avx512")

        # Live multi-ISA load dispatch with synthetic host_isa objects.
        host_avail = default_wheel_isa_targets()
        if "x86_64_avx2" in host_avail:
            out_dir = tmp_path / "isa_live"
            build_wheel_aot_artifacts(
                {"ops": Schedule(_k_affine)},
                out_dir,
                isa_targets=("generic", "x86_64_avx2"),
                openmp=False,
            )
            loaded_gen = load_wheel_aot_bundle(out_dir, "ops", host_isa=h_legacy)
            assert loaded_gen.selected_isa == "generic"
            loaded_avx2 = load_wheel_aot_bundle(out_dir, "ops", host_isa=h_avx2)
            assert loaded_avx2.selected_isa == "x86_64_avx2"

    def test_sha256_tamper_rejection_is_fail_closed(self, tmp_path: Path) -> None:
        """Tampered or missing binary raises AOTVerificationError (never falls back)."""
        out_dir = tmp_path / "tamper"
        manifest = build_wheel_aot_artifacts(
            {"ops": Schedule(_k_affine)},
            out_dir,
            isa_targets=("generic",),
            openmp=False,
        )
        art = manifest.get_bundle("ops").isa_artifacts["generic"]
        so_path = out_dir / art.filename

        fallback_called = False

        def _fallback() -> AOTBundle:
            nonlocal fallback_called
            fallback_called = True
            return AOTBundle(name="ops", kernels={"_k_affine": Schedule(_k_affine)})

        # Tamper 1 byte in the .so file.
        data = bytearray(so_path.read_bytes())
        data[-1] ^= 0xFF
        so_path.write_bytes(bytes(data))

        with pytest.raises(AOTVerificationError, match="SHA-256 mismatch"):
            load_wheel_aot_bundle(
                out_dir, "ops", fallback_builder=_fallback, verify_sha256=True
            )
        assert not fallback_called, "Must NEVER silently fall back on tampered binary!"

        # Missing binary listed in manifest -> also fail-closed!
        so_path.unlink()
        with pytest.raises(AOTVerificationError, match="missing"):
            load_wheel_aot_bundle(
                out_dir, "ops", fallback_builder=_fallback, verify_sha256=True
            )
        assert not fallback_called

        # Corrupted manifest.json -> fail-closed!
        (out_dir / "manifest.json").write_text("{not valid json", encoding="utf-8")
        with pytest.raises(AOTVerificationError, match="Malformed"):
            load_wheel_aot_bundle(out_dir, "ops", fallback_builder=_fallback)

    def test_editable_fallback_builder_and_disk_cache(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Editable install falls back and caches on disk (0 cc on warm reload)."""
        empty_pkg_dir = tmp_path / "editable_pkg"
        empty_pkg_dir.mkdir()
        fb_cache = tmp_path / "fb_cache"

        with pytest.raises(FileNotFoundError):
            load_wheel_aot_bundle(empty_pkg_dir, "editable_ops")

        def _builder() -> AOTBundle:
            return AOTBundle(
                name="editable_ops",
                kernels={"affine": Schedule(_k_affine)},
                openmp=False,
            )

        # Cold fallback builds and caches.
        lib1 = load_wheel_aot_bundle(
            empty_pkg_dir,
            "editable_ops",
            fallback_builder=_builder,
            fallback_cache_dir=fb_cache,
        )
        assert lib1.from_wheel is False
        x = np.linspace(1.0, 5.0, 11, dtype=np.float64)
        y = np.full_like(x, np.nan)
        lib1.affine(x, y)
        np.testing.assert_allclose(y, 2.5 * x + 1.25, rtol=1e-13, atol=1e-13)

        # Warm fallback reload hits cache with ZERO subprocess.run calls!
        def _no_cc(*_a: object, **_kw: object) -> None:
            raise AssertionError("cache hit must not run cc")

        monkeypatch.setattr(subprocess, "run", _no_cc)
        lib2 = load_wheel_aot_bundle(
            empty_pkg_dir,
            "editable_ops",
            fallback_builder=_builder,
            fallback_cache_dir=fb_cache,
        )
        assert lib2.from_wheel is False
        y2 = np.full_like(x, np.nan)
        lib2.affine(x, y2)
        np.testing.assert_allclose(y2, 2.5 * x + 1.25, rtol=1e-13, atol=1e-13)

    def test_package_module_loading_build_hooks_and_cli(self, tmp_path: Path) -> None:
        """ModuleType loading, hatch_hook, build_ext helper, and CLI subcommand."""
        # 1. Hatchling hook helper + make_hatch_build_hook
        proj = tmp_path / "pkg_proj"
        proj.mkdir()
        build_data: dict[str, object] = {}
        hook_cls = make_hatch_build_hook(
            lambda: {"pkg_ops": Schedule(_k_affine)},
            package_subpath="demo_pkg/_aot",
            isa_targets=("generic",),
            openmp=False,
        )
        hook_inst = hook_cls()
        hook_inst.root = str(proj)
        hook_inst.target_name = "wheel"
        hook_inst.initialize("standard", build_data)

        assert build_data["pure_python"] is False
        assert build_data["infer_tag"] is True
        force_inc = build_data["force_include"]
        assert isinstance(force_inc, dict)
        assert any(v == "demo_pkg/_aot/manifest.json" for v in force_inc.values())
        assert any("pkg_ops_generic." in v for v in force_inc.values())

        # Direct hatch_hook call
        bd2: dict[str, object] = {}
        hatch_hook(
            {"pkg_ops": Schedule(_k_affine)},
            tmp_path / "hatch_direct",
            bd2,
            package_prefix="demo_pkg/_aot",
            isa_targets=("generic",),
            openmp=False,
        )
        assert bd2["pure_python"] is False

        # ModuleType loading via synthetic package object
        mod = types.ModuleType("_demo_aot_pkg")
        mod.__file__ = str(tmp_path / "hatch_direct" / "__init__.py")
        loaded = load_wheel_aot_bundle(mod, "pkg_ops", verify_sha256=True)
        assert loaded.from_wheel is True

        # 2. Setuptools build_ext helper
        build_lib = tmp_path / "build_lib"
        run_build_ext_aot(
            {"ext_ops": Schedule(_k_affine)},
            build_lib,
            "my_pkg/_aot",
            isa_targets=("generic",),
            openmp=False,
        )
        assert (build_lib / "my_pkg" / "_aot" / "manifest.json").is_file()

        # 3. CLI `loopty aot-wheel-build`
        spec_file = tmp_path / "wheel_spec.py"
        spec_file.write_text(
            """
from loopty import Arr, Fin, Real, Schedule, dims, kernel
from loopty.aot.wheel import AOTBundle

(n,) = dims("n")

@kernel
def cli_scale(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]) -> None:
    for i in Fin[n]:
        y[i] = 4.0 * x[i] - 1.0

def get_bundles():
    return [
        AOTBundle(
            name="cli_ops", kernels={"cli_scale": Schedule(cli_scale)}, openmp=False
        )
    ]
""",
            encoding="utf-8",
        )
        cli_out = tmp_path / "cli_out"
        from loopty.cli import main as cli_main

        rc = cli_main(
            [
                "aot-wheel-build",
                f"{spec_file}:get_bundles",
                "--out-dir",
                str(cli_out),
                "--isa",
                "generic",
                "--no-openmp",
            ]
        )
        assert rc == 0
        loaded_cli = load_wheel_aot_bundle(cli_out, "cli_ops", verify_sha256=True)
        x = np.array([1.0, 2.0, 3.0], dtype=np.float64)
        y = np.full_like(x, np.nan)
        loaded_cli.cli_scale(x, y)
        np.testing.assert_allclose(y, 4.0 * x - 1.0, rtol=1e-13, atol=1e-13)

    def test_subprocess_zero_loopy_wheel_build_and_load(self, tmp_path: Path) -> None:
        """Fresh interpreter with loopy blocked builds LIR & loads wheel bundles."""
        # Pre-build an affine Schedule wheel bundle in parent process, then
        # verify BOTH loading it AND building/loading an LIRKernel wheel bundle
        # succeed in a fresh subprocess with `loopy` completely blocked.
        pre_dir = tmp_path / "pre_affine"
        build_wheel_aot_artifacts(
            {"pre_ops": Schedule(_k_affine)},
            pre_dir,
            isa_targets=("generic",),
            openmp=False,
        )
        lir_dir = tmp_path / "z_loopy"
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
import loopty.aot.wheel as wheel_alias
import loopty.backends.aot.wheel as wheel_real
assert wheel_alias is wheel_real

from loopty.aot.wheel import build_wheel_aot_artifacts, load_wheel_aot_bundle
from loopty.ir.lir import (
    F64, I64, LIRBinary, LIRConst, LIRFor, LIRKernel, LIRLoad, LIRParam, LIRStore,
    LIRVar,
)

# 1. Load pre-compiled affine wheel bundle with ZERO loopy
pre_lib = load_wheel_aot_bundle(Path({str(pre_dir)!r}), "pre_ops", verify_sha256=True)
x = np.array([1.0, -2.0, 5.5], dtype=np.float64)
y = np.full_like(x, np.nan)
pre_lib._k_affine(x, y)
assert np.allclose(y, 2.5 * x + 1.25)

# 2. Build + load LIRKernel wheel bundle with ZERO loopy
n_var, i_var = LIRVar("n", I64), LIRVar("i", I64)
inc = LIRKernel(
    name="inc",
    params=(
        LIRParam("x", F64, shape=(n_var,), readonly=True),
        LIRParam("y", F64, shape=(n_var,), readonly=False),
        LIRParam("n", I64),
    ),
    body=(
        LIRFor(
            "i", LIRConst(0, I64), n_var,
            body=(
                LIRStore(
                    "y", (i_var,),
                    LIRBinary(
                        "+", LIRLoad("x", (i_var,), F64), LIRConst(3.0, F64), F64
                    ),
                ),
            ),
        ),
    ),
)
out_dir = Path({str(lir_dir)!r})
build_wheel_aot_artifacts(
    {{"z_ops": inc}}, out_dir, isa_targets=("generic",), openmp=False
)
lib = load_wheel_aot_bundle(out_dir, "z_ops", verify_sha256=True)
y2 = np.full_like(x, np.nan)
lib.inc(x, y2)
assert np.allclose(y2, x + 3.0)
assert "loopy" not in sys.modules
"""
        env = dict(
            **{k: v for k, v in __import__("os").environ.items()},
            PYTHONPATH=str(REPO_SRC),
        )
        subprocess.run([sys.executable, "-c", probe], check=True, env=env)


# ---------------------------------------------------------------------------
# 2. Deliverable B: loopty.DispatchBundle
# ---------------------------------------------------------------------------


class TestDispatchBundle:
    def test_multi_dtype_and_const_specialization_with_schedule_factory(self) -> None:
        """Lazy specialization on (dtype, *const_args) across f32/f64/c128."""
        bundle = DispatchBundle(
            _k_axpy_generic,
            targets=("c",),
            fallback_order=("c",),
            schedule_factory=lambda s: s,
            compile_options={"openmp": False},
        )

        # float64, factor=3
        x64 = np.linspace(-1.0, 2.0, 17, dtype=np.float64)
        y64 = np.full_like(x64, np.nan)
        bundle(x64, y64, factor=3)
        np.testing.assert_allclose(y64, 3.0 * x64 + 1.0, rtol=1e-13, atol=1e-13)

        # float32, factor=5
        x32 = np.linspace(-1.0, 2.0, 19, dtype=np.float32)
        y32 = np.full_like(x32, np.nan)
        bundle(x32, y32, factor=5)
        np.testing.assert_allclose(y32, 5.0 * x32 + 1.0, rtol=1e-6, atol=1e-6)

        # complex128, default factor=2
        xc = np.array([1 + 2j, -3 + 0.5j, 0 - 1j], dtype=np.complex128)
        yc = np.full_like(xc, np.nan)
        bundle(xc, yc)
        np.testing.assert_allclose(yc, 2.0 * xc + 1.0, rtol=1e-13, atol=1e-13)

        # Size-0 edge case + warm cache hit on (float64, factor=3)
        x0 = np.empty(0, dtype=np.float64)
        y0 = np.empty(0, dtype=np.float64)
        bundle(x0, y0, factor=3)

        st = bundle.stats()
        assert st["compilations"] == 3
        assert st["misses"] == 3
        assert st["hits"] == 1
        assert st["calls"] == 4
        assert st["cache_size"] == 3

    def test_call_plan_shape_overlap_and_readonly_checks(self) -> None:
        """Unified CallPlan checks reject shape mismatches, aliasing, and RO outputs."""
        bundle = DispatchBundle(
            _k_affine,
            targets=("c",),
            compile_options={"openmp": False},
        )
        x = np.linspace(0.0, 1.0, 16, dtype=np.float64)
        y = np.full_like(x, np.nan)
        bundle(x, y)
        np.testing.assert_allclose(y, 2.5 * x + 1.25, rtol=1e-13, atol=1e-13)

        # 1. Shape mismatch
        with pytest.raises((ValueError, TypeError)):
            bundle(x, np.empty(12, dtype=np.float64))

        # 2. Aliased input/output buffer
        with pytest.raises(ValueError):
            bundle(x, x)

        # 3. Overlapping slice views
        buf = np.arange(20, dtype=np.float64)
        with pytest.raises(ValueError):
            bundle(buf[:-1], buf[1:])

        # 4. Read-only output buffer
        ro = np.zeros(16, dtype=np.float64)
        ro.setflags(write=False)
        with pytest.raises(ValueError):
            bundle(x, ro)

        # 5. Unified guard on a non-CallPlan callable target (simulated wasm/custom)
        calls: list[int] = []

        def _custom_compiled(x_arr: np.ndarray, y_arr: np.ndarray) -> None:
            calls.append(len(x_arr))
            y_arr[:] = 2.5 * x_arr + 1.25

        custom_bundle = DispatchBundle(
            _k_affine,
            targets=("c",),
            schedule_factory=lambda knl, _t: _custom_compiled,
        )
        # Attach term-backed guard explicitly via a tiny wrapper returning term
        # or test _UnifiedTargetGuard directly with _k_affine.term.
        from loopty.runtime._dispatch_helpers import _UnifiedTargetGuard

        guard = _UnifiedTargetGuard("custom_affine", term=_k_affine.term)
        with pytest.raises(ValueError):
            guard.validate((buf[:-1], buf[1:]), {})
        with pytest.raises(ValueError):
            guard.validate((x, ro), {})
        guard.validate((x, y), {})
        assert custom_bundle(x, y) is None
        assert calls == [16]

    def test_bind_fast_path_parity_and_buffer_swap(self) -> None:
        """bind() uses native BoundCallPlan, matches NumPy, and swaps cleanly."""
        bundle = DispatchBundle(
            _k_axpy_generic,
            targets=("c",),
            compile_options={"openmp": False},
        )
        x = np.linspace(-3.0, 3.0, 25, dtype=np.float64)
        y = np.full_like(x, np.nan)
        bound = bundle.bind(x, y, factor=4)

        assert bound.target == "c"
        assert bound.uses_native_bound_call_plan is True

        bound()
        np.testing.assert_allclose(y, 4.0 * x + 1.0, rtol=1e-13, atol=1e-13)
        assert bound.call_count == 1

        # Mutate input in place and re-invoke bound() with zero allocations.
        x[:] = np.linspace(1.0, 10.0, 25, dtype=np.float64)
        y[:] = np.nan
        bound()
        np.testing.assert_allclose(y, 4.0 * x + 1.0, rtol=1e-13, atol=1e-13)
        assert bound.call_count == 2

        # Same-layout buffer swap via keyword override & .replace().
        y2 = np.full_like(x, np.nan)
        bound(y=y2)
        np.testing.assert_allclose(y2, 4.0 * x + 1.0, rtol=1e-13, atol=1e-13)

        x2 = np.linspace(-5.0, -1.0, 25, dtype=np.float64)
        bound2 = bound.replace(x=x2)
        y[:] = np.nan
        bound2()
        np.testing.assert_allclose(y, 4.0 * x2 + 1.0, rtol=1e-13, atol=1e-13)

        # Mismatched layout swap rejected!
        with pytest.raises((ValueError, TypeError)):
            bound(y=np.empty(10, dtype=np.float64))

    def test_fallback_order_stage_lru_eviction_and_clear_cache(self) -> None:
        """Fallback from unavailable OpenCL/CUDA to C, @stage support, LRU & clear."""
        # OpenCL without queue falls back to C automatically.
        fb_bundle = DispatchBundle(
            _k_affine,
            targets=("opencl", "c"),
            fallback_order=("opencl", "c"),
            compile_options={"openmp": False},
        )
        x = np.linspace(0.0, 2.0, 13, dtype=np.float64)
        y = np.full_like(x, np.nan)
        fb_bundle(x, y)
        np.testing.assert_allclose(y, 2.5 * x + 1.25, rtol=1e-13, atol=1e-13)
        assert fb_bundle.stats()["fallbacks"] == 1

        # Disallowed explicit target raises ValueError.
        with pytest.raises(ValueError, match="not enabled"):
            fb_bundle(x, y, target="cuda")

        # @stage support
        @stage(openmp=False)
        def simple_stage(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]) -> None:
            for i in Fin[n]:
                y[i] = 3.0 * x[i] - 2.0

        stage_bundle = DispatchBundle(simple_stage, targets=("c",))
        ys = np.full_like(x, np.nan)
        stage_bundle(x, ys)
        np.testing.assert_allclose(ys, 3.0 * x - 2.0, rtol=1e-13, atol=1e-13)

        # Bounded LRU eviction + clear_cache
        lru_bundle = DispatchBundle(
            _k_axpy_generic,
            targets=("c",),
            max_cache_entries=2,
            compile_options={"openmp": False},
        )
        for factor in (1, 2, 3):
            out = np.full_like(x, np.nan)
            lru_bundle(x, out, factor=factor)
            np.testing.assert_allclose(out, factor * x + 1.0, rtol=1e-13, atol=1e-13)

        st = lru_bundle.stats()
        assert st["cache_size"] == 2
        assert st["evictions"] == 1
        assert lru_bundle.clear_cache() == 2
        assert lru_bundle.stats()["cache_size"] == 0

    def test_thread_safe_concurrent_specialization_deduplication(self) -> None:
        """Concurrent cold callers on same (dtype, const) compile exactly once."""
        bundle = DispatchBundle(
            _k_axpy_generic,
            targets=("c",),
            compile_options={"openmp": False},
        )
        n_threads = 8
        barrier = __import__("threading").Barrier(n_threads)

        def _worker(tid: int) -> float:
            x = np.linspace(float(tid), float(tid) + 5.0, 31, dtype=np.float64)
            y = np.full_like(x, np.nan)
            barrier.wait(timeout=15.0)
            bundle(x, y, factor=7)
            return float(np.max(np.abs(y - (7.0 * x + 1.0))))

        with concurrent.futures.ThreadPoolExecutor(max_workers=n_threads) as pool:
            errs = list(pool.map(_worker, range(n_threads)))

        assert max(errs) < 1e-12
        st = bundle.stats()
        assert st["compilations"] == 1, f"Expected 1 deduplicated compile, got {st}"
        assert st["calls"] == n_threads

    def test_weakref_zero_leak_on_call_and_bind(self) -> None:
        """DispatchBundle retains ZERO strong references to user arrays."""
        bundle = DispatchBundle(
            _k_axpy_generic,
            targets=("c",),
            compile_options={"openmp": False},
        )

        # 1. Direct __call__ leaves zero refs to user arrays.
        x1 = np.linspace(0.0, 1.0, 32, dtype=np.float64)
        y1 = np.full_like(x1, np.nan)
        wx1 = weakref.ref(x1)
        wy1 = weakref.ref(y1)
        bundle(x1, y1, factor=2)
        np.testing.assert_allclose(y1, 2.0 * x1 + 1.0, rtol=1e-13, atol=1e-13)
        del x1, y1
        gc.collect()
        assert wx1() is None, "DispatchBundle.__call__ leaked input array ref!"
        assert wy1() is None, "DispatchBundle.__call__ leaked output array ref!"

        # 2. bind() holds arrays ONLY on the returned handle; dropping frees them.
        x2 = np.linspace(1.0, 2.0, 32, dtype=np.float64)
        y2 = np.full_like(x2, np.nan)
        wx2 = weakref.ref(x2)
        wy2 = weakref.ref(y2)
        bound = bundle.bind(x2, y2, factor=2)
        bound()
        np.testing.assert_allclose(y2, 2.0 * x2 + 1.0, rtol=1e-13, atol=1e-13)
        del bound, x2, y2
        gc.collect()
        assert wx2() is None, "DispatchBundle.bind() leaked strong ref to bound input!"
        assert wy2() is None, "DispatchBundle.bind() leaked strong ref to bound output!"

        # Bundle cache stays warm after user arrays are collected.
        assert bundle.stats()["cache_size"] == 1
        assert json.dumps(bundle.stats())  # pure JSON-serializable metadata
