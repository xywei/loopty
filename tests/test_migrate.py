"""Tests for :mod:`loopty.migrate` (Loopy, OpenCL C, and CUDA C migration)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import loopy as lp
import numpy as np
import pytest

from loopty import (
    Arr,
    Fin,
    MigrationCertificate,
    MigrationDraft,
    Real,
    Schedule,
    from_cuda,
    from_loopy,
    from_opencl,
    kernel,
    verify_migration,
)
from loopty.cli import main as cli_main


@pytest.fixture(scope="module")
def opencl_queue():
    cl = pytest.importorskip("pyopencl")
    pytest.importorskip("pyopencl.array")
    try:
        ctx = cl.create_some_context(interactive=False)
        return cl.CommandQueue(ctx)
    except Exception as exc:  # pragma: no cover - no OpenCL device
        pytest.skip(f"no OpenCL device available: {exc}")


# {{{ Lazy import hygiene


def test_migrate_lazy_import_hygiene() -> None:
    """Importing loopty and loopty.migrate must not eagerly import heavy deps."""
    probe = """import sys
import loopty
import loopty.migrate
for name in (
    "from_loopy", "from_opencl", "from_cuda",
    "verify_migration", "MigrationDraft", "MigrationCertificate",
):
    getattr(loopty, name)
    getattr(loopty.migrate, name)
bad = [m for m in ("loopy", "islpy", "pyopencl") if m in sys.modules]
assert not bad, f"eagerly imported: {bad}"
"""
    subprocess.run([sys.executable, "-c", probe], check=True)


# }}}


# {{{ Tier 1: Loopy -> Loopty lifter + symbolic & differential verification


def test_from_loopy_1d_axpy_proved_and_verified() -> None:
    tunit = lp.make_kernel(
        "{ [i] : 0 <= i < n }",
        "y[i] = y[i] + a * x[i]",
        [
            lp.GlobalArg("x", np.float64, shape=("n",)),
            lp.GlobalArg("y", np.float64, shape=("n",)),
            lp.ValueArg("a", np.float64),
            lp.ValueArg("n", np.int32),
        ],
        name="axpy",
        lang_version=(2018, 2),
    )
    draft = from_loopy(tunit)
    assert isinstance(draft, MigrationDraft)
    assert draft.kernel_name == "axpy"
    assert draft.source_kind == "loopy"
    assert draft.extracted_args == ("x", "y", "a")
    assert "n" in draft.extracted_sizes
    assert "Arr[Fin[n], Real]" in draft.kernel_source

    cert = verify_migration(tunit, draft, benchmark=True)
    assert isinstance(cert, MigrationCertificate)
    assert cert.passed is True
    assert cert.obligations_summary["refuted"] == 0
    assert cert.obligations_summary["decided"] > 0
    assert cert.symbolic_equivalence == "proved"
    assert cert.differential_passed is True
    assert cert.cases_tested >= 8
    assert cert.max_abs_err is not None and cert.max_abs_err <= 1e-12
    assert cert.max_ulp_err is not None and cert.max_ulp_err <= 4
    assert cert.failure_witness is None
    assert cert.speedup is not None and cert.speedup > 0.0


def test_from_loopy_2d_transpose_and_scale() -> None:
    tunit = lp.make_kernel(
        "{ [i, j] : 0 <= i < m and 0 <= j < n }",
        "B[j, i] = alpha * A[i, j] + 1.0",
        [
            lp.GlobalArg("A", np.float64, shape=("m", "n")),
            lp.GlobalArg("B", np.float64, shape=("n", "m")),
            lp.ValueArg("alpha", np.float64),
            lp.ValueArg("m", np.int32),
            lp.ValueArg("n", np.int32),
        ],
        name="transpose_scale",
        lang_version=(2018, 2),
    )
    draft = from_loopy(tunit)
    assert "Arr[Fin[m], Fin[n], Real]" in draft.kernel_source
    assert "Arr[Fin[n], Fin[m], Real]" in draft.kernel_source

    cert = verify_migration(tunit, draft)
    assert cert.passed is True
    assert cert.symbolic_equivalence == "proved"
    assert cert.differential_passed is True
    assert cert.max_abs_err is not None and cert.max_abs_err <= 1e-12


def test_from_loopy_matvec_reduction() -> None:
    tunit = lp.make_kernel(
        "{ [i, k] : 0 <= i < m and 0 <= k < n }",
        "y[i] = sum(k, A[i, k] * x[k])",
        [
            lp.GlobalArg("A", np.float64, shape=("m", "n")),
            lp.GlobalArg("x", np.float64, shape=("n",)),
            lp.GlobalArg("y", np.float64, shape=("m",)),
            lp.ValueArg("m", np.int32),
            lp.ValueArg("n", np.int32),
        ],
        name="matvec",
        lang_version=(2018, 2),
    )
    draft = from_loopy(tunit)
    assert "reduce_sum(" in draft.kernel_source

    cert = verify_migration(tunit, draft)
    assert cert.passed is True
    assert cert.symbolic_equivalence == "proved"
    assert cert.differential_passed is True
    assert cert.max_abs_err is not None and cert.max_abs_err <= 1e-11


def test_from_loopy_gemm_reduction() -> None:
    tunit = lp.make_kernel(
        "{ [i, j, k] : 0 <= i < m and 0 <= j < n and 0 <= k < p }",
        "C[i, j] = sum(k, A[i, k] * B[k, j])",
        [
            lp.GlobalArg("A", np.float64, shape=("m", "p")),
            lp.GlobalArg("B", np.float64, shape=("p", "n")),
            lp.GlobalArg("C", np.float64, shape=("m", "n")),
            lp.ValueArg("m", np.int32),
            lp.ValueArg("n", np.int32),
            lp.ValueArg("p", np.int32),
        ],
        name="gemm",
        lang_version=(2018, 2),
    )
    draft = from_loopy(tunit)
    assert "reduce_sum(" in draft.kernel_source

    cert = verify_migration(tunit, draft)
    assert cert.passed is True
    assert cert.symbolic_equivalence == "proved"
    assert cert.differential_passed is True
    assert cert.max_abs_err is not None and cert.max_abs_err <= 1e-11


def test_from_loopy_gpu_scheduled_tags_and_local_memory(opencl_queue) -> None:
    """Hardware tags (g.0, l.0, unr) and LOCAL temporaries lift cleanly to Schedule."""
    tunit = lp.make_kernel(
        "{ [i, j] : 0 <= i < n and 0 <= j < 4 }",
        """
        buf[j] = x[i, j] * 2.0
        y[i, j] = buf[j] + 1.0
        """,
        [
            lp.GlobalArg("x", np.float64, shape=("n", 4)),
            lp.GlobalArg("y", np.float64, shape=("n", 4)),
            lp.TemporaryVariable(
                "buf", np.float64, shape=(4,), address_space=lp.AddressSpace.LOCAL
            ),
            lp.ValueArg("n", np.int32),
        ],
        name="gpu_local_scale",
        lang_version=(2018, 2),
    )
    tunit = lp.tag_inames(tunit, {"i": "g.0", "j": "unr"})

    draft = from_loopy(tunit)
    assert ".on_groups(gpu_local_scale.i)" in draft.schedule_source
    assert ".unroll(gpu_local_scale.j)" in draft.schedule_source
    assert ".set_memory(gpu_local_scale.buf, 'local')" in draft.schedule_source

    kern, sched = draft.load()
    assert sched.target == "opencl"
    assert "i" in sched.tags and sched.tags["i"] == "g.0"
    assert "j" in sched.tags and sched.tags["j"] == "unr"

    # Also test split_iname (g.0 + l.0) GPU schedule lifting + live OpenCL verification
    tunit_axpy = lp.make_kernel(
        "{ [i] : 0 <= i < n }",
        "y[i] = y[i] + a * x[i]",
        [
            lp.GlobalArg("x", np.float32, shape=("n",)),
            lp.GlobalArg("y", np.float32, shape=("n",)),
            lp.ValueArg("a", np.float32),
            lp.ValueArg("n", np.int32),
        ],
        name="gpu_axpy",
        lang_version=(2018, 2),
    )
    tunit_gpu = lp.split_iname(tunit_axpy, "i", 64, outer_tag="g.0", inner_tag="l.0")
    draft_gpu = from_loopy(tunit_gpu)
    assert ".split(gpu_axpy.i, 64)" in draft_gpu.schedule_source
    assert ".on_groups(gpu_axpy.i.outer)" in draft_gpu.schedule_source
    assert ".on_items(gpu_axpy.i.inner)" in draft_gpu.schedule_source

    cert = verify_migration(tunit_gpu, draft_gpu, queue=opencl_queue)
    assert cert.passed is True
    assert cert.symbolic_equivalence == "proved"
    assert cert.differential_passed is True
    assert cert.max_abs_err is not None and cert.max_abs_err <= 1e-5
    assert cert.cost_report is not None
    assert cert.cost_report["wg"] == 64
    assert cert.cost_report["occupancy_pct"] is not None


def test_from_loopy_math_predicate_and_max_reduction() -> None:
    tunit = lp.make_kernel(
        "{ [i, j] : 0 <= i < m and 0 <= j < n }",
        "out[i] = max(j, sqrt(A[i, j]))",
        [
            lp.GlobalArg("A", np.float64, shape=("m", "n")),
            lp.GlobalArg("out", np.float64, shape=("m",)),
            lp.ValueArg("m", np.int32),
            lp.ValueArg("n", np.int32),
        ],
        name="row_max_sqrt",
        lang_version=(2018, 2),
    )
    draft = from_loopy(tunit)
    assert "reduce_max(" in draft.kernel_source
    assert "from loopty.math import sqrt" in draft.full_source

    cert = verify_migration(tunit, draft)
    assert cert.passed is True
    assert cert.symbolic_equivalence == "proved"
    assert cert.differential_passed is True


def test_from_loopy_vectorize_tag() -> None:
    tunit = lp.make_kernel(
        "{ [i] : 0 <= i < n }",
        "y[i] = 2.0 * x[i] + 1.0",
        [
            lp.GlobalArg("x", np.float32, shape=("n",)),
            lp.GlobalArg("y", np.float32, shape=("n",)),
            lp.ValueArg("n", np.int32),
        ],
        name="vec_scale",
        lang_version=(2018, 2),
    )
    tunit_vec = lp.split_iname(tunit, "i", 4, inner_tag="vec")
    draft = from_loopy(tunit_vec)
    assert ".vectorize(vec_scale.i, width=4)" in draft.schedule_source

    cert = verify_migration(tunit_vec, draft)
    assert cert.passed is True
    assert cert.symbolic_equivalence == "proved"
    assert cert.differential_passed is True


def test_from_loopy_warns_on_unsupported_constructs() -> None:
    tunit = lp.make_kernel(
        "{ [i] : 0 <= i < n }",
        """
        y[i] = x[i] + 1.0 {id=w}
        ... gbarrier {dep=w}
        """,
        [
            lp.GlobalArg("x", np.float64, shape=("n",)),
            lp.GlobalArg("y", np.float64, shape=("n",)),
            lp.ValueArg("n", np.int32),
        ],
        name="with_barrier",
        lang_version=(2018, 2),
    )
    draft = from_loopy(tunit)
    assert any("barrier" in w.lower() for w in draft.warnings)


# }}}


# {{{ Tier 2: OpenCL C -> Loopty + live PyOpenCL differential verification


def test_from_opencl_1d_axpy_f64_and_f32_live_cl(opencl_queue) -> None:
    cl_f64 = """
    __kernel void cl_axpy_f64(
        __global const double *x,
        __global double *y,
        const double alpha,
        const int n
    ) {
        int i = get_global_id(0);
        if (i < n) {
            y[i] = y[i] + alpha * x[i];
        }
    }
    """
    draft64 = from_opencl(cl_f64)
    assert draft64.kernel_name == "cl_axpy_f64"
    assert draft64.source_kind == "opencl"
    assert "Arr[Fin[n], Real]" in draft64.kernel_source
    assert ".on_groups(cl_axpy_f64.i.outer)" in draft64.schedule_source
    assert ".on_items(cl_axpy_f64.i.inner)" in draft64.schedule_source

    cert64 = verify_migration(cl_f64, draft64, source_kind="opencl", queue=opencl_queue)
    assert cert64.passed is True
    assert cert64.obligations_summary["refuted"] == 0
    assert cert64.differential_passed is True
    assert cert64.max_abs_err is not None and cert64.max_abs_err <= 1e-12
    assert cert64.cost_report is not None and cert64.cost_report["wg"] == 64

    cl_f32 = """
    __kernel void cl_axpy_f32(
        __global const float *x,
        __global float *y,
        const float alpha,
        const int n
    ) {
        int i = get_global_id(0);
        if (i >= n) return;
        y[i] += alpha * x[i];
    }
    """
    draft32 = from_opencl(cl_f32)
    assert "Arr[Fin[n], np.float32]" in draft32.kernel_source
    cert32 = verify_migration(cl_f32, draft32, source_kind="opencl", queue=opencl_queue)
    assert cert32.passed is True
    assert cert32.differential_passed is True
    assert cert32.max_abs_err is not None and cert32.max_abs_err <= 1e-5


def test_from_opencl_2d_transpose_live_cl(opencl_queue) -> None:
    cl_transpose = """
    __kernel void cl_transpose(
        __global const double *A,
        __global double *B,
        const int M,
        const int N
    ) {
        int i = get_global_id(0);
        int j = get_global_id(1);
        if (i < M && j < N) {
            B[j * M + i] = A[i * N + j];
        }
    }
    """
    draft = from_opencl(cl_transpose)
    assert "Arr[Fin[M], Fin[N], Real]" in draft.kernel_source
    assert "Arr[Fin[N], Fin[M], Real]" in draft.kernel_source
    assert "B[j, i] = A[i, j]" in draft.kernel_source

    cert = verify_migration(
        cl_transpose, draft, source_kind="opencl", queue=opencl_queue
    )
    assert cert.passed is True
    assert cert.differential_passed is True
    assert cert.max_abs_err is not None and cert.max_abs_err == 0.0
    assert cert.cost_report is not None and cert.cost_report["wg"] == 256


def test_from_opencl_matvec_and_gemm_live_cl(opencl_queue) -> None:
    cl_matvec = """
    __kernel void cl_matvec(
        __global const double *A,
        __global const double *x,
        __global double *y,
        const int M,
        const int K
    ) {
        int i = get_global_id(0);
        if (i < M) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                acc += A[i * K + k] * x[k];
            }
            y[i] = acc;
        }
    }
    """
    draft_mv = from_opencl(cl_matvec)
    assert "reduce_sum(" in draft_mv.kernel_source
    cert_mv = verify_migration(
        cl_matvec, draft_mv, source_kind="opencl", queue=opencl_queue
    )
    assert cert_mv.passed is True
    assert cert_mv.differential_passed is True
    assert cert_mv.max_abs_err is not None and cert_mv.max_abs_err <= 1e-12

    cl_gemm = """
    __kernel void cl_gemm(
        __global const double *A,
        __global const double *B,
        __global double *C,
        const int M,
        const int N,
        const int K
    ) {
        int row = get_global_id(1);
        int col = get_global_id(0);
        if (row < M && col < N) {
            double sum = 0.0;
            for (int k = 0; k < K; ++k) {
                sum += A[row * K + k] * B[k * N + col];
            }
            C[row * N + col] = sum;
        }
    }
    """
    draft_gemm = from_opencl(cl_gemm)
    assert "reduce_sum(" in draft_gemm.kernel_source
    assert "Arr[Fin[M], Fin[K], Real]" in draft_gemm.kernel_source
    assert "Arr[Fin[K], Fin[N], Real]" in draft_gemm.kernel_source
    assert "Arr[Fin[M], Fin[N], Real]" in draft_gemm.kernel_source

    cert_gemm = verify_migration(
        cl_gemm, draft_gemm, source_kind="opencl", queue=opencl_queue
    )
    assert cert_gemm.passed is True
    assert cert_gemm.differential_passed is True
    assert cert_gemm.max_abs_err is not None and cert_gemm.max_abs_err <= 1e-11


# }}}


# {{{ Tier 2: CUDA C -> Loopty + NumPy reference differential verification


def test_from_cuda_1d_2d_and_reduction_verified() -> None:
    cu_axpy = """
    __global__ void cuda_axpy(
        const double* __restrict__ x,
        double* __restrict__ y,
        double alpha,
        int n
    ) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < n) {
            y[i] = y[i] + alpha * x[i];
        }
    }
    """
    draft1 = from_cuda(cu_axpy)
    assert draft1.source_kind == "cuda"
    assert draft1.kernel_name == "cuda_axpy"
    assert "Arr[Fin[n], Real]" in draft1.kernel_source

    def ref_axpy(x, y, alpha):
        y[:] = y + alpha * x

    cert1 = verify_migration(cu_axpy, draft1, source_kind="cuda", reference=ref_axpy)
    assert cert1.passed is True
    assert cert1.differential_passed is True
    assert cert1.max_abs_err is not None and cert1.max_abs_err <= 1e-12

    cu_gemm = """
    __global__ void cuda_gemm(
        const float* __restrict__ A,
        const float* __restrict__ B,
        float* __restrict__ C,
        int M,
        int N,
        int K
    ) {
        int row = blockIdx.y * blockDim.y + threadIdx.y;
        int col = blockIdx.x * blockDim.x + threadIdx.x;
        if (row < M && col < N) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) {
                acc += A[row * K + k] * B[k * N + col];
            }
            C[row * N + col] = acc;
        }
    }
    """
    draft2 = from_cuda(cu_gemm)
    assert "Arr[Fin[M], Fin[K], np.float32]" in draft2.kernel_source
    assert "reduce_sum(" in draft2.kernel_source

    def ref_gemm(A, B, C):
        C[:] = A @ B

    cert2 = verify_migration(ref_gemm, draft2, source_kind="cuda")
    assert cert2.passed is True
    assert cert2.differential_passed is True
    assert cert2.max_abs_err is not None and cert2.max_abs_err <= 1e-4


def test_from_cuda_detects_shared_barrier_warp_and_atomic_warnings() -> None:
    cu_advanced = """
    __global__ void advanced_reduce(const float *x, float *out, int n) {
        __shared__ float tile[64];
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < n) {
            float val = __shfl_down_sync(0xffffffff, x[i], 1);
            __syncthreads();
            atomicAdd(&out[0], val);
        }
    }
    """
    draft = from_cuda(cu_advanced)
    joined = "\n".join(draft.warnings).lower()
    assert "__shared__" in joined or "__local" in joined
    assert "barrier" in joined or "__syncthreads" in joined
    assert "warp" in joined
    assert "atomic" in joined


# }}}


# {{{ Negative tests: zero-trust oracle MUST catch bugs!


def test_verify_migration_catches_wrong_sign_loopy() -> None:
    legacy = lp.make_kernel(
        "{ [i] : 0 <= i < n }",
        "y[i] = y[i] + a * x[i]",
        [
            lp.GlobalArg("x", np.float64, shape=("n",)),
            lp.GlobalArg("y", np.float64, shape=("n",)),
            lp.ValueArg("a", np.float64),
            lp.ValueArg("n", np.int32),
        ],
        name="axpy_bug",
        lang_version=(2018, 2),
    )

    @kernel
    def buggy_axpy(
        x: Arr[Fin[n], Real],  # noqa: F821
        y: Arr[Fin[n], Real],  # noqa: F821
        a: Real,
    ):
        for i in y.dom:
            y[i] = y[i] - a * x[i]  # WRONG SIGN

    cert = verify_migration(legacy, buggy_axpy)
    assert cert.passed is False
    assert cert.symbolic_equivalence == "failed"
    assert cert.differential_passed is False
    assert cert.failure_witness is not None
    assert "output=y" in cert.failure_witness


def test_verify_migration_catches_off_by_one_domain() -> None:
    legacy = lp.make_kernel(
        "{ [i] : 0 <= i < n }",
        "y[i] = x[i] * 2.0",
        [
            lp.GlobalArg("x", np.float64, shape=("n",)),
            lp.GlobalArg("y", np.float64, shape=("n",)),
            lp.ValueArg("n", np.int32),
        ],
        name="scale_ref",
        lang_version=(2018, 2),
    )

    @kernel
    def off_by_one(
        x: Arr[Fin[n], Real],  # noqa: F821
        y: Arr[Fin[n], Real],  # noqa: F821
    ):
        for i in y.dom:
            if i + 1 < y.dom.size:
                y[i] = x[i] * 2.0

    cert = verify_migration(legacy, off_by_one)
    assert cert.passed is False
    assert cert.differential_passed is False
    assert cert.failure_witness is not None


def test_verify_migration_catches_swapped_transpose_index(opencl_queue) -> None:
    cl_transpose = """
    __kernel void tr_ref(
        __global const double *A,
        __global double *B,
        const int N
    ) {
        int i = get_global_id(0);
        int j = get_global_id(1);
        if (i < N && j < N) {
            B[j * N + i] = A[i * N + j];
        }
    }
    """

    @kernel
    def buggy_tr(
        A: Arr[Fin[N], Fin[N], Real],  # noqa: F821
        B: Arr[Fin[N], Fin[N], Real],  # noqa: F821
    ):
        for i in B.dom:
            for j in B.dom[i]:
                B[i, j] = A[i, j]  # SWAPPED: identity instead of transpose!

    sched = (
        Schedule(buggy_tr, target="opencl").on_groups(buggy_tr.i).on_items(buggy_tr.j)
    )
    cert = verify_migration(
        cl_transpose, (buggy_tr, sched), source_kind="opencl", queue=opencl_queue
    )
    assert cert.passed is False
    assert cert.differential_passed is False
    assert cert.failure_witness is not None
    assert "output=B" in cert.failure_witness


# }}}


# {{{ Certificate formatting and CLI `loopty migrate` end-to-end


def test_certificate_markdown_and_json_formatting(opencl_queue) -> None:
    cl_src = """
    __kernel void vec_scale(
        __global const double *x,
        __global double *y,
        const double s,
        const int n
    ) {
        int i = get_global_id(0);
        if (i < n) {
            y[i] = s * x[i];
        }
    }
    """
    draft = from_opencl(cl_src)
    cert = verify_migration(cl_src, draft, source_kind="opencl", queue=opencl_queue)
    md = cert.to_markdown()
    assert "## Loopty Migration Certificate: `vec_scale` (PASS)" in md
    assert "| Formal obligations | **PASS**" in md
    assert "| Differential parity | **PASS" in md
    assert "| Static cost model |" in md

    parsed = json.loads(cert.to_json())
    assert parsed["kernel_name"] == "vec_scale"
    assert parsed["passed"] is True
    assert parsed["differential_passed"] is True
    assert parsed["cost_report"]["wg"] == 64


def test_cli_migrate_opencl_and_loopy_end_to_end(tmp_path: Path) -> None:
    # 1. OpenCL .cl file via CLI with --verify, --output, --report, --json
    cl_file = tmp_path / "saxpy.cl"
    cl_file.write_text(
        """
__kernel void saxpy(__global const float *x, __global float *y, float a, int n) {
    int i = get_global_id(0);
    if (i < n) {
        y[i] = a * x[i] + y[i];
    }
}
""",
        encoding="utf-8",
    )
    out_py = tmp_path / "saxpy_loopty.py"
    report_md = tmp_path / "saxpy_cert.md"
    report_json = tmp_path / "saxpy_cert.json"

    rc = cli_main(
        [
            "migrate",
            str(cl_file),
            "--verify",
            "--output",
            str(out_py),
            "--report",
            str(report_md),
            "--json",
            str(report_json),
        ]
    )
    assert rc == 0
    assert out_py.is_file() and "@kernel" in out_py.read_text(encoding="utf-8")
    assert report_md.is_file() and "PASS" in report_md.read_text(encoding="utf-8")
    data = json.loads(report_json.read_text(encoding="utf-8"))
    assert data["passed"] is True

    # 2. Loopy .py file via CLI with --verify
    lp_file = tmp_path / "legacy_lp.py"
    lp_file.write_text(
        """
import loopy as lp
import numpy as np

tunit = lp.make_kernel(
    "{ [i] : 0 <= i < n }",
    "y[i] = 3.0 * x[i]",
    [
        lp.GlobalArg("x", np.float64, shape=("n",)),
        lp.GlobalArg("y", np.float64, shape=("n",)),
        lp.ValueArg("n", np.int32),
    ],
    name="scale3",
    lang_version=(2018, 2),
)
""",
        encoding="utf-8",
    )
    lp_out = tmp_path / "scale3_loopty.py"
    lp_report = tmp_path / "scale3_cert.md"
    rc2 = cli_main(
        [
            "migrate",
            str(lp_file),
            "--kind",
            "loopy",
            "--verify",
            "--output",
            str(lp_out),
            "--report",
            str(lp_report),
        ]
    )
    assert rc2 == 0
    assert "PROVED" in lp_report.read_text(encoding="utf-8")
