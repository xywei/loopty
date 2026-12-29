# SPDX-License-Identifier: MIT
"""End-to-end tests for checked transform presets and disk-cached zero-loopy C99.

Covers:
1. Preset registry (``list_presets``, ``get_preset``, ``TransformPreset``,
   ``apply_preset``, ``Schedule.apply_preset``, ``Kernel.compile``) with
   ``.explain()``, ``.history``, and exact evidence labels.
2. Every built-in preset end-to-end:
   - ``"cpu_fast"`` on dense GEMM (4x12 register-accumulator hoisting) and
     3D 7-point stencil (``< 1e-12`` vs NumPy),
   - ``"cpu_ragged_csr"`` on CSR SpMM via ``LIRSchedule`` (``< 1e-12`` vs NumPy),
   - ``"cpu_tensor_sweep"`` (even/odd ``fold_symmetric`` + 3D separable sweep),
   - ``"cpu_recurrence"`` (register-resident scalar-carry + outer OpenMP),
   - ``"aot_native"`` and ``"aot_wasm"`` (self-contained bundles + ``AOTArena``),
   - ``"gpu_opencl"`` and ``"gpu_cuda"`` (checked workgroup tagging + codegen,
     plus crisp diagnostic when ``loopy`` is unavailable).
3. Persistent content-addressed disk cache (``loopty.backends.c_cache``):
   - SHA-256 key determinism & sensitivity,
   - ``< 5 ms`` warm reload (both memory and disk tiers) with ``cache_hit=True``,
   - ``0o700``/``0o600`` permissions & symlink refusal,
   - ``clear_c_cache()``, ``c_cache_stats()``, ``cache=False``, and transparent
     ``LoopyBackend`` fallback.
4. Strict zero-``loopy`` isolation (AST audit + ``sys.modules['loopy'] = None``
   fresh subprocess test).
"""

from __future__ import annotations

import ast
import os
import stat
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

from loopty import (
    Arr,
    DType,
    Fin,
    Nat,
    Real,
    Schedule,
    TransformPreset,
    apply_preset,
    c_cache_stats,
    clear_c_cache,
    dims,
    emit_code,
    get_preset,
    kernel,
    list_presets,
    reduce_sum,
    require,
)
from loopty.backends.c_cache import (
    UnsafeCCache,
    c_cache_dir,
    c_cache_key,
    clear_c_cache_memory,
)
from loopty.ir.lir import (
    F64,
    I64,
    LIRBinary,
    LIRConst,
    LIRFor,
    LIRKernel,
    LIRLet,
    LIRLoad,
    LIRParam,
    LIRStore,
    LIRVar,
)

REPO_SRC = Path(__file__).resolve().parents[1] / "src"

_m, _k, _n, _nx, _ny, _nz, _nb, _nt = dims("m k n nx ny nz nb nt")


# ---------------------------------------------------------------------------
# Test Kernels
# ---------------------------------------------------------------------------


@kernel
def _k_gemm(
    a: Arr[Fin[_m], Fin[_k], Real],
    b: Arr[Fin[_k], Fin[_n], Real],
    c: Arr[Fin[_m], Fin[_n], Real],
):
    for i, j in c.dom:
        c[i, j] = reduce_sum(a[i, r] * b[r, j] for r in a.dom[1])


@kernel
def _k_stencil_3d(
    u: Arr[Fin[_nx + 2], Fin[_ny + 2], Fin[_nz + 2], Real],
    out: Arr[Fin[_nx], Fin[_ny], Fin[_nz], Real],
):
    for i, j, k in out.dom:
        out[i, j, k] = 0.5 * u[i + 1, j + 1, k + 1] + (1.0 / 12.0) * (
            u[i, j + 1, k + 1]
            + u[i + 2, j + 1, k + 1]
            + u[i + 1, j, k + 1]
            + u[i + 1, j + 2, k + 1]
            + u[i + 1, j + 1, k]
            + u[i + 1, j + 1, k + 2]
        )


@kernel
def _k_sym_matvec(
    mat: Arr[Fin[8], Fin[8], Real],
    x: Arr[Fin[8], Real],
    y: Arr[Fin[8], Real],
):
    for k in y.dom:
        y[k] = reduce_sum(mat[k, j] * x[j] for j in x.dom)


@kernel
def _k_tensor_sweep_3d(
    w: Arr[Fin[_nx], Fin[_nx], Real],
    u: Arr[Fin[_nx], Fin[_ny], Fin[_nz], Real],
    out: Arr[Fin[_nx], Fin[_ny], Fin[_nz], Real],
):
    for i, j, k in out.dom:
        out[i, j, k] = reduce_sum(w[i, p] * u[p, j, k] for p in Fin[_nx])


@kernel
def _k_batched_recurrence(
    alpha: Real,
    x: Arr[Fin[_nb], Fin[_nt], Real],
    y: Arr[Fin[_nb], Fin[_nt], Real],
):
    require(_nt >= 1)
    for b in Fin[_nb]:
        y[b, 0] = x[b, 0]
        for t in Fin[_nt - 1]:
            y[b, t + 1] = alpha * y[b, t] + x[b, t + 1]


@kernel
def _k_vec_add(
    n: Nat,
    x: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
    out: Arr[Fin[n], Real],  # noqa: F821
):
    for i in Fin[n]:
        out[i] = x[i] + 2.0 * y[i]


def _make_csr_spmm_lir() -> LIRKernel:
    """CSR SpMM LIRKernel with indirect B[col_idx[p], j] gather."""
    n_rows = LIRVar("n_rows", I64)
    n_cols = LIRVar("n_cols", I64)
    nnz = LIRVar("nnz", I64)
    k = LIRVar("k", I64)
    row = LIRVar("row", I64)
    p = LIRVar("p", I64)
    j = LIRVar("j", I64)
    return LIRKernel(
        name="csr_spmm_preset",
        params=(
            LIRParam("y", F64, shape=(n_rows, k)),
            LIRParam(
                "row_ptr",
                I64,
                shape=(LIRBinary("+", n_rows, LIRConst(1, I64), I64),),
                readonly=True,
            ),
            LIRParam("col_idx", I64, shape=(nnz,), readonly=True),
            LIRParam("vals", F64, shape=(nnz,), readonly=True),
            LIRParam("b_mat", F64, shape=(n_cols, k), readonly=True),
            LIRParam("n_rows", I64),
            LIRParam("n_cols", I64),
            LIRParam("nnz", I64),
            LIRParam("k", I64),
        ),
        body=(
            LIRFor(
                var="row",
                start=0,
                stop=n_rows,
                step=1,
                body=(
                    LIRLet("row_start", LIRLoad("row_ptr", (row,), I64)),
                    LIRLet(
                        "row_end",
                        LIRLoad(
                            "row_ptr",
                            (LIRBinary("+", row, LIRConst(1, I64), I64),),
                            I64,
                        ),
                    ),
                    LIRFor(
                        var="p",
                        start=LIRVar("row_start", I64),
                        stop=LIRVar("row_end", I64),
                        step=1,
                        body=(
                            LIRFor(
                                var="j",
                                start=0,
                                stop=k,
                                step=1,
                                body=(
                                    LIRStore(
                                        "y",
                                        (row, j),
                                        LIRBinary(
                                            "*",
                                            LIRLoad("vals", (p,), F64),
                                            LIRLoad(
                                                "b_mat",
                                                (LIRLoad("col_idx", (p,), I64), j),
                                                F64,
                                            ),
                                            F64,
                                        ),
                                        op="+",
                                    ),
                                ),
                            ),
                        ),
                    ),
                ),
            ),
        ),
    )


@pytest.fixture(scope="module")
def _gemm_cpu_fast_sched() -> Schedule:
    return Schedule(_k_gemm).apply_preset("cpu_fast")


@pytest.fixture(scope="module")
def _gemm_cpu_fast_seq_sched() -> Schedule:
    return Schedule(_k_gemm).apply_preset("cpu_fast", openmp=False)


@pytest.fixture(scope="module")
def _vec_add_cpu_fast_sched() -> Schedule:
    return Schedule(_k_vec_add).apply_preset("cpu_fast")


@pytest.fixture
def isolated_c_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    cache_root = tmp_path / "loopty_cache"
    monkeypatch.setenv("LOOPTY_CACHE_DIR", str(cache_root))
    monkeypatch.delenv("LOOPTY_NO_DISK_CACHE", raising=False)
    clear_c_cache()
    return cache_root / "aot_c_cache"


# ---------------------------------------------------------------------------
# 1. Preset Registry, Introspection & Evidence Reporting
# ---------------------------------------------------------------------------


class TestPresetRegistry:
    def test_list_and_get_presets(self) -> None:
        names = list_presets()
        assert names == (
            "cpu_fast",
            "cpu_ragged_csr",
            "cpu_tensor_sweep",
            "cpu_recurrence",
            "gpu_opencl",
            "gpu_cuda",
            "aot_native",
            "aot_wasm",
        )
        for name in names:
            preset = get_preset(name)
            assert isinstance(preset, TransformPreset)
            assert preset.name == name
            assert len(preset.history) >= 1
            desc = preset.explain()
            assert name in desc
            assert "Evidence classes" in desc
            assert get_preset(preset) is preset

        with pytest.raises(ValueError, match="Unknown transform preset"):
            get_preset("does_not_exist")

    def test_apply_preset_preserves_immutability_and_records_history(
        self, _gemm_cpu_fast_seq_sched: Schedule
    ) -> None:
        base = Schedule(_k_gemm)
        assert base.preset is None
        assert base.history == ()

        sched = _gemm_cpu_fast_seq_sched
        assert base.preset is None
        assert base.history == ()
        assert sched.preset is not None
        assert sched.preset.preset == "cpu_fast"
        assert len(sched.history) >= 4
        assert len(sched.preset.history) >= 4
        assert "ISL-decided" in sched.preset.evidence_summary
        explained = sched.explain()
        assert "cpu_fast" in explained
        assert "ISL-decided" in explained


# ---------------------------------------------------------------------------
# 2. CPU Presets End-to-End (Numerical Parity < 1e-12 & Checked Evidence)
# ---------------------------------------------------------------------------


class TestCPUPresetsEndToEnd:
    def test_cpu_fast_gemm_4x12_register_hoisting_and_parity(
        self,
        isolated_c_cache: Path,
        _gemm_cpu_fast_sched: Schedule,
        _gemm_cpu_fast_seq_sched: Schedule,
    ) -> None:
        fn = _gemm_cpu_fast_sched.compile("c")
        assert fn.preset is not None
        assert fn.preset.preset == "cpu_fast"
        assert getattr(fn, "backend", None) == "loopy"
        assert "ISL-decided" in fn.evidence
        assert "loopy-lowered" in fn.evidence
        assert "#pragma omp parallel for" in fn.c_source

        rng = np.random.default_rng(7)
        for m, k, n in ((1, 1, 1), (5, 7, 13), (24, 16, 36), (37, 29, 43)):
            a = rng.standard_normal((m, k))
            b = rng.standard_normal((k, n))
            c = np.full((m, n), np.nan)
            fn(a, b, c)
            assert float(np.max(np.abs(c - a @ b))) < 1e-12

        # Explicit backend="lir" opt-in retains register-accumulator hoisting.
        fn_lir = _gemm_cpu_fast_sched.compile("c", backend="lir")
        assert "__reg_" in fn_lir.c_source
        assert "structural-checked" in fn_lir.evidence

        # openmp=False override disables OpenMP parallel pragmas cleanly.
        fn_seq = _gemm_cpu_fast_seq_sched.compile("c", openmp=False)
        assert "#pragma omp parallel for" not in fn_seq.c_source
        c2 = np.zeros((16, 24))
        a2 = rng.standard_normal((16, 12))
        b2 = rng.standard_normal((12, 24))
        fn_seq(a2, b2, c2)
        assert float(np.max(np.abs(c2 - a2 @ b2))) < 1e-12

    def test_cpu_fast_3d_stencil_parity(self, isolated_c_cache: Path) -> None:
        fn = Schedule(_k_stencil_3d).compile(
            "c", preset="cpu_fast", tile_size=(8, 8), verify_readback=True
        )
        assert "ISL-decided" in fn.evidence
        assert fn.plain_readback_report is not None
        assert fn.plain_readback_report.evidence_label == "readback-checked"

        # Pragma-free schedule is directly readback-checked on the emitted source.
        fn_plain = Schedule(_k_stencil_3d).compile("c", verify_readback=True)
        assert "readback-checked" in fn_plain.evidence

        rng = np.random.default_rng(11)
        nx, ny, nz = 10, 12, 14
        u = rng.standard_normal((nx + 2, ny + 2, nz + 2))
        out = np.zeros((nx, ny, nz))
        fn(u, out)
        expected = 0.5 * u[1:-1, 1:-1, 1:-1] + (1.0 / 12.0) * (
            u[:-2, 1:-1, 1:-1]
            + u[2:, 1:-1, 1:-1]
            + u[1:-1, :-2, 1:-1]
            + u[1:-1, 2:, 1:-1]
            + u[1:-1, 1:-1, :-2]
            + u[1:-1, 1:-1, 2:]
        )
        assert float(np.max(np.abs(out - expected))) < 1e-12

    def test_cpu_ragged_csr_spmm_lir_schedule(self, isolated_c_cache: Path) -> None:
        from loopty.ir.lir_schedule import LIRSchedule

        lsched0 = LIRSchedule(_make_csr_spmm_lir())
        lsched = lsched0.apply_preset("cpu_ragged_csr", chunk_size=4, openmp=True)
        assert lsched.preset is not None
        assert lsched.preset.preset == "cpu_ragged_csr"
        assert "cpu_ragged_csr" in lsched.explain()
        applied = {s.step.split("(")[0] for s in lsched.preset.applied_steps}
        assert {
            "stage_gather",
            "chunk_ragged",
            "parallelize_disjoint",
            "on_region",
            "optimize_lir",
        } <= applied
        assert "structural-checked" in lsched.preset.evidence_summary
        assert "ISL-decided" in lsched.preset.evidence_summary

        fn = lsched.compile(openmp=True)
        assert "#pragma omp parallel for" in fn.c_source

        rng = np.random.default_rng(123)
        n_rows, n_cols, k = 10, 14, 15
        row_nnzs = [0, 2, 4, 7, 8, 1, 5, 0, 9, 3]
        row_ptr = [0]
        col_idx_list: list[int] = []
        for cnt in row_nnzs:
            cols = sorted(int(c) for c in rng.choice(n_cols, size=cnt, replace=False))
            col_idx_list.extend(cols)
            row_ptr.append(len(col_idx_list))
        row_ptr_arr = np.array(row_ptr, dtype=np.int64)
        col_idx_arr = np.array(col_idx_list, dtype=np.int64)
        vals_arr = rng.standard_normal(len(col_idx_list))
        b_mat = rng.standard_normal((n_cols, k))
        y = np.zeros((n_rows, k), dtype=np.float64)

        fn(
            y=y,
            row_ptr=row_ptr_arr,
            col_idx=col_idx_arr,
            vals=vals_arr,
            b_mat=b_mat,
            n_rows=n_rows,
            n_cols=n_cols,
            nnz=len(col_idx_list),
            k=k,
        )

        ref = np.zeros((n_rows, k), dtype=np.float64)
        for r in range(n_rows):
            for idx in range(row_ptr[r], row_ptr[r + 1]):
                ref[r] += vals_arr[idx] * b_mat[col_idx_list[idx]]
        assert float(np.max(np.abs(y - ref))) < 1e-12

    def test_cpu_tensor_sweep_parity_fold_and_3d_sweep(
        self, isolated_c_cache: Path
    ) -> None:
        # 1. Centrosymmetric contraction with checked even/odd fold_symmetric.
        rng = np.random.default_rng(19)
        raw = rng.standard_normal((8, 8))
        sym_mat = 0.5 * (raw + raw[::-1, ::-1])
        x = rng.standard_normal(8)
        y = np.zeros(8)

        sched_sym = apply_preset(
            Schedule(_k_sym_matvec), "cpu_tensor_sweep", parity="even_odd"
        )
        assert sched_sym.preset is not None
        assert any(
            s.step.startswith("fold_symmetric") and s.status == "applied"
            for s in sched_sym.preset.history
        )
        fn_sym = sched_sym.compile("c")
        fn_sym(sym_mat, x, y)
        assert float(np.max(np.abs(y - sym_mat @ x))) < 1e-12

        # 2. Separable 3D sweep along X -> Y -> Z (with centrosymmetric W).
        nx, ny, nz = 8, 6, 10
        w_raw = rng.standard_normal((nx, nx))
        w = 0.5 * (w_raw + w_raw[::-1, ::-1])
        u = rng.standard_normal((nx, ny, nz))
        out = np.zeros((nx, ny, nz))
        fn_sweep = _k_tensor_sweep_3d.compile(preset="cpu_tensor_sweep")
        fn_sweep(w, u, out)
        ref = np.einsum("ip,pjk->ijk", w, u)
        assert float(np.max(np.abs(out - ref))) < 1e-12

    def test_cpu_recurrence_scalar_carry_and_outer_parallel(
        self, isolated_c_cache: Path
    ) -> None:
        sched = apply_preset(Schedule(_k_batched_recurrence), "cpu_recurrence")
        assert sched.preset is not None
        assert sched.preset.preset == "cpu_recurrence"
        # Outer batch loop b is parallelized; carried t loop stays sequential.
        assert any(
            s.step == "parallel(b)" and s.status == "applied"
            for s in sched.preset.history
        )
        fn = sched.compile("c")
        assert "#pragma omp parallel for" in fn.c_source

        rng = np.random.default_rng(29)
        nb, nt = 12, 20
        alpha = 0.75
        x = rng.standard_normal((nb, nt))
        y = np.zeros((nb, nt))
        fn(alpha, x, y)

        ref = np.zeros_like(y)
        ref[:, 0] = x[:, 0]
        for t in range(nt - 1):
            ref[:, t + 1] = alpha * ref[:, t] + x[:, t + 1]
        assert float(np.max(np.abs(y - ref))) < 1e-12


# ---------------------------------------------------------------------------
# 3. AOT & GPU Presets End-to-End
# ---------------------------------------------------------------------------


class TestAOTAndGPUPresets:
    def test_aot_native_preset_builds_loads_and_matches_numpy(
        self, tmp_path: Path
    ) -> None:
        artifact = Schedule(_k_gemm).compile(
            preset="aot_native",
            output_dir=tmp_path / "native_bundle",
            lib_name="gemm_preset_aot",
            arena_bytes=65536,
            verify_readback=False,
        )
        assert artifact.shared_lib_path is not None
        assert artifact.shared_lib_path.is_file()
        assert artifact.static_lib_path is not None
        assert artifact.static_lib_path.is_file()
        assert artifact.manifest_path.is_file()

        lib = artifact.load()
        rng = np.random.default_rng(41)
        a = rng.standard_normal((16, 12))
        b = rng.standard_normal((12, 24))
        c = np.zeros((16, 24))
        lib.gemm(a=a, b=b, c=c) if hasattr(lib, "gemm") else getattr(lib, "_k_gemm")(
            a=a, b=b, c=c
        )
        assert float(np.max(np.abs(c - a @ b))) < 1e-12

    def test_aot_wasm_preset_builds_single_threaded_wasm_bundle(
        self, tmp_path: Path
    ) -> None:
        artifact = Schedule(_k_vec_add).compile(
            preset="aot_wasm",
            output_dir=tmp_path / "wasm_bundle",
            lib_name="vec_add_wasm",
            arena_bytes=32768,
            verify_readback=False,
        )
        src_path = artifact.wasm_c_path or artifact.source_path
        assert src_path is not None and src_path.is_file()
        assert artifact.manifest_path.is_file()
        c_text = src_path.read_text(encoding="utf-8")
        assert "#pragma omp" not in c_text

    def test_gpu_opencl_and_gpu_cuda_codegen(self) -> None:
        sched_ocl = Schedule(_k_vec_add).apply_preset("gpu_opencl", local_size=32)
        assert sched_ocl.target == "opencl"
        assert sched_ocl.preset is not None
        assert sched_ocl.preset.preset == "gpu_opencl"
        code_ocl = emit_code(sched_ocl)
        assert "__kernel" in code_ocl

        sched_cuda = Schedule(_k_vec_add).apply_preset("gpu_cuda", local_size=32)
        assert sched_cuda.target == "cuda"
        assert sched_cuda.preset is not None
        assert sched_cuda.preset.preset == "gpu_cuda"
        code_cuda = emit_code(sched_cuda)
        assert "__global__" in code_cuda

    def test_gpu_opencl_crisp_diagnostic_when_loopy_missing(self) -> None:
        probe = """from __future__ import annotations
import sys
sys.modules["loopy"] = None
from loopty import Arr, Fin, Nat, Real, Schedule, kernel

@kernel
def add1(n: Nat, x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    for i in Fin[n]:
        y[i] = x[i] + 1.0

try:
    Schedule(add1).compile(preset="gpu_opencl")
except ImportError as exc:
    msg = str(exc)
    assert "loopy" in msg.lower(), msg
else:
    raise AssertionError("Expected ImportError when loopy is absent for gpu_opencl")
"""
        subprocess.run([sys.executable, "-c", probe], check=True)


# ---------------------------------------------------------------------------
# 4. Persistent Disk Cache (c_cache.py): Speed, Security & Fallback
# ---------------------------------------------------------------------------


class TestPersistentCCache:
    def test_warm_memory_and_disk_reload_under_5ms(
        self, isolated_c_cache: Path, _vec_add_cpu_fast_sched: Schedule
    ) -> None:
        # 1st compile: cold miss.
        fn1 = _vec_add_cpu_fast_sched.compile("c")
        assert fn1.cache_hit is False
        assert fn1.cache_tier == "miss"
        assert fn1.so_path.is_file()
        assert isolated_c_cache in fn1.so_path.parents

        # Verify owner-only permissions on POSIX.
        if os.name == "posix":
            dir_mode = stat.S_IMODE(os.lstat(isolated_c_cache).st_mode)
            so_mode = stat.S_IMODE(os.lstat(fn1.so_path).st_mode)
            meta_mode = stat.S_IMODE(
                os.lstat(fn1.so_path.with_suffix(".meta.json")).st_mode
            )
            assert dir_mode & 0o077 == 0
            assert so_mode & 0o077 == 0
            assert meta_mode & 0o077 == 0

        # 2nd compile: L1 memory hit (< 5 ms).
        fn2 = _vec_add_cpu_fast_sched.compile("c")
        assert fn2.cache_hit is True
        assert fn2.cache_tier == "memory"
        assert fn2.load_time_ms < 5.0

        # 3rd compile after clearing memory cache: L2 persistent disk hit (< 5 ms).
        disk_times_ms: list[float] = []
        fn3 = fn2
        for _ in range(3):
            clear_c_cache_memory()
            fn3 = _vec_add_cpu_fast_sched.compile("c")
            assert fn3.cache_hit is True
            assert fn3.cache_tier == "disk"
            assert fn3.load_time_ms < 50.0
            disk_times_ms.append(fn3.load_time_ms)
        assert min(disk_times_ms) < 5.0, f"disk reloads: {disk_times_ms}"

        stats = c_cache_stats()
        assert stats["enabled"] is True
        assert stats["entries"] >= 1
        assert stats["hits"] >= 2
        assert stats["disk_hits"] >= 1
        assert stats["mem_hits"] >= 1

        # Verify correctness of disk-reloaded callable.
        x = np.arange(32, dtype=np.float64)
        y = np.linspace(1.0, 4.0, 32, dtype=np.float64)
        out = np.zeros(32, dtype=np.float64)
        fn3(32, x, y, out)
        np.testing.assert_allclose(out, x + 2.0 * y)

        # cache=False bypasses cache.
        fn_uncached = _vec_add_cpu_fast_sched.compile("c", cache=False)
        assert fn_uncached.cache_hit is False

        # clear_c_cache empties entries cleanly.
        cleared = clear_c_cache()
        assert cleared["removed_files"] >= 1
        assert c_cache_stats()["entries"] == 0

    def test_cache_key_canonicalization_and_sensitivity(self) -> None:
        src_a = "void f(int n) {   \n  return;\n}\r\n"
        src_b = "void f(int n) {\n  return;\n}\n"
        k1 = c_cache_key(
            src_a, compiler_id="gcc-13", cflags=("-O3",), openmp=True, isa_tag="x86"
        )
        k2 = c_cache_key(
            src_b, compiler_id="gcc-13", cflags=("-O3",), openmp=True, isa_tag="x86"
        )
        assert k1 == k2

        k_diff_omp = c_cache_key(
            src_a, compiler_id="gcc-13", cflags=("-O3",), openmp=False, isa_tag="x86"
        )
        k_diff_isa = c_cache_key(
            src_a, compiler_id="gcc-13", cflags=("-O3",), openmp=True, isa_tag="arm64"
        )
        k_diff_flags = c_cache_key(
            src_a, compiler_id="gcc-13", cflags=("-O2",), openmp=True, isa_tag="x86"
        )
        assert len({k1, k_diff_omp, k_diff_isa, k_diff_flags}) == 4

    def test_symlink_cache_dir_refused_safely(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        real_dir = tmp_path / "real_target"
        real_dir.mkdir(mode=0o700)
        link_dir = tmp_path / "symlink_cache"
        link_dir.symlink_to(real_dir)

        monkeypatch.setenv("LOOPTY_CACHE_DIR", str(link_dir))
        clear_c_cache_memory()
        assert c_cache_dir() == link_dir / "aot_c_cache"

        # Symlink ancestor must be refused with UnsafeCCache; compile still works.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", UnsafeCCache)
            fn = Schedule(_k_vec_add).compile("c")
        assert any(issubclass(w.category, UnsafeCCache) for w in caught)
        assert real_dir not in fn.so_path.parents

        x = np.array([1.0, 2.0, 3.0, 4.0])
        y = np.array([10.0, 20.0, 30.0, 40.0])
        out = np.zeros(4)
        fn(4, x, y, out)
        np.testing.assert_allclose(out, x + 2.0 * y)

    def test_transparent_loopy_fallback_and_explicit_backend_opt_in(
        self, isolated_c_cache: Path
    ) -> None:
        # 1. Explicit backend="loopy" opt-in works cleanly.
        fn_lp = Schedule(_k_vec_add).compile("c", backend="loopy")
        x = np.array([1.0, 2.0, 3.0, 4.0])
        y = np.array([0.5, 1.5, 2.5, 3.5])
        out = np.zeros(4)
        fn_lp(4, x, y, out)
        np.testing.assert_allclose(out, x + 2.0 * y)

        # 2. Polymorphic DType kernel transparently falls back to LoopyBackend.
        T = DType("T")

        @kernel
        def poly_scale(
            x: Arr[Fin[n], T],  # noqa: F821
            y: Arr[Fin[n], T],  # noqa: F821
        ):
            for i in x.dom:
                y[i] = 3 * x[i]

        fn_poly = Schedule(poly_scale, target="c").compile()
        xf = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        yf = np.zeros_like(xf)
        fn_poly(xf, yf)
        np.testing.assert_allclose(yf, 3.0 * xf)


# ---------------------------------------------------------------------------
# 5. Strict Zero-loopy Isolation (AST + Fresh Subprocess)
# ---------------------------------------------------------------------------


class TestZeroLoopyIsolation:
    def test_ast_zero_loopy_imports_in_presets_and_c_cache(self) -> None:
        paths = [
            *sorted((REPO_SRC / "loopty/schedule/presets").rglob("*.py")),
            REPO_SRC / "loopty/backends/c_cache.py",
        ]
        for path in paths:
            rel = path.relative_to(REPO_SRC)
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert not alias.name.startswith("loopy"), (
                            f"Forbidden loopy import in {rel}:{node.lineno}"
                        )
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    assert not mod.startswith("loopy"), (
                        f"Forbidden loopy import in {rel}:{node.lineno}"
                    )

    def test_subprocess_zero_loopy_end_to_end_and_warm_cache_reload(
        self, tmp_path: Path
    ) -> None:
        # 1. Pure non-affine LIRKernel / LIRSchedule runs with sys.modules['loopy']=None
        #    and achieves < 5 ms persistent disk-cache warm reloads.
        cache_dir = tmp_path / "subproc_cache"
        probe = f"""from __future__ import annotations
import os, sys
os.environ["LOOPTY_CACHE_DIR"] = {str(cache_dir)!r}
sys.modules["loopy"] = None

import numpy as np
from loopty import clear_c_cache
from loopty.backends.c_cache import clear_c_cache_memory, compile_lir_c_cached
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

n = LIRVar("n", I64)
i = LIRVar("i", I64)
knl = LIRKernel(
    name="lir_axpy_cached",
    params=(
        LIRParam("x", F64, shape=(n,), readonly=True),
        LIRParam("y", F64, shape=(n,), readonly=False),
        LIRParam("n", I64),
    ),
    body=(
        LIRFor(
            "i",
            LIRConst(0, I64),
            n,
            body=(
                LIRStore(
                    "y",
                    (i,),
                    LIRBinary(
                        "+", LIRLoad("y", (i,), F64), LIRLoad("x", (i,), F64), F64
                    ),
                ),
            ),
        ),
    ),
)

clear_c_cache()
fn1 = compile_lir_c_cached(knl, openmp=False)
assert fn1.cache_hit is False

disk_times = []
for _ in range(3):
    clear_c_cache_memory()
    fn2 = compile_lir_c_cached(knl, openmp=False)
    assert fn2.cache_hit is True
    assert fn2.cache_tier == "disk"
    assert fn2.load_time_ms < 50.0
    disk_times.append(fn2.load_time_ms)
assert min(disk_times) < 5.0, f"disk reloads took {{disk_times}} ms"

x = np.arange(32, dtype=np.float64)
y = np.ones(32, dtype=np.float64)
fn2(x=x, y=y, n=32)
assert float(np.max(np.abs(y - (x + 1.0)))) < 1e-12
assert sys.modules.get("loopy") is None
"""
        subprocess.run([sys.executable, "-c", probe], check=True)

        # 2. Affine Schedule.compile("c", preset="cpu_fast") lowers via loopy
        #    and hits the same persistent disk cache (< 5 ms warm reload).
        cache_dir_lp = tmp_path / "subproc_cache_loopy"
        probe_lp = f"""from __future__ import annotations
import os
os.environ["LOOPTY_CACHE_DIR"] = {str(cache_dir_lp)!r}

import numpy as np
from loopty import Arr, Fin, Real, Schedule, kernel, reduce_sum, clear_c_cache
from loopty.backends.c_cache import clear_c_cache_memory

@kernel
def gemm(
    a: Arr[Fin[m], Fin[k], Real],
    b: Arr[Fin[k], Fin[n], Real],
    c: Arr[Fin[m], Fin[n], Real],
):
    for i, j in c.dom:
        c[i, j] = reduce_sum(a[i, r] * b[r, j] for r in a.dom[1])

clear_c_cache()
sched_gemm = Schedule(gemm).apply_preset("cpu_fast")
fn1 = sched_gemm.compile("c")
assert fn1.cache_hit is False
assert getattr(fn1, "backend", None) == "loopy"

disk_times = []
for _ in range(3):
    clear_c_cache_memory()
    fn2 = sched_gemm.compile("c")
    assert fn2.cache_hit is True
    assert fn2.cache_tier == "disk"
    assert fn2.load_time_ms < 50.0
    disk_times.append(fn2.load_time_ms)
assert min(disk_times) < 5.0, f"disk reloads took {{disk_times}} ms"

rng = np.random.default_rng(5)
A = rng.standard_normal((20, 14))
B = rng.standard_normal((14, 28))
C = np.zeros((20, 28))
fn2(A, B, C)
assert float(np.max(np.abs(C - A @ B))) < 1e-12

fn3 = gemm.compile(preset="cpu_fast")
assert fn3.cache_hit is True
C3 = np.zeros((20, 28))
fn3(A, B, C3)
assert float(np.max(np.abs(C3 - A @ B))) < 1e-12
"""
        subprocess.run([sys.executable, "-c", probe_lp], check=True)
