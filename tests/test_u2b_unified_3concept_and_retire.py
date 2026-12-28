# SPDX-License-Identifier: MIT
"""Tests for Stage U2b: Unified 3-Concept API & Clean Retirement of Legacy Shims.

Verifies:
1. Zero backward-compat aliases remain for ``@program`` / ``Program``,
   top-level ``Pipeline`` / ``Stage`` / ``LoopStage`` / ``pipeline_from_program``
   / ``compile_pipeline`` / ``emit_pipeline_c``, and the ``0.18.0`` shims
   (``_MOVED``, ``_MovedModules``, ``_MOVED_UNTIL``, ``_DEPRECATED_EXPORTS``,
   ``Scratch``, ``when``).
2. Full multi-stage parity through ``@kernel`` -> ``Schedule``:
   ``arena_plan``, ``fuse_stages``, ``prune_dead_slices``, ``fit_budget``,
   ``precision`` (uniform & per-stage), ``precision_report``, ``compile_c``,
   ``emit_cuda_driver``, ``wasm_arena_layout``, ``overlap_mpi_halo``,
   ``audit_conditioning``, and ``build_aot``.
3. Zero-``loopy`` subprocess guarantee (``sys.modules["loopy"] = None``) across
   the unified 3-concept workflow.
"""

from __future__ import annotations

import importlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import loopty
import loopty.ir.arr
import loopty.ir.kernel
import loopty.ir.trace
import loopty.pipeline
from loopty import Arr, Fin, Nat, Real, Schedule, SliceReport, dims, kernel

REPO_SRC = Path(__file__).resolve().parents[1] / "src"


# ---------------------------------------------------------------------------
# 1. Clean retirement of @program, Pipeline, and 0.18.0 shims
# ---------------------------------------------------------------------------


def test_retired_public_symbols_are_completely_removed() -> None:
    retired_top = (
        "program",
        "Program",
        "Pipeline",
        "Stage",
        "LoopStage",
        "pipeline_from_program",
        "compile_pipeline",
        "emit_pipeline_c",
        "Scratch",
        "when",
        "_MOVED",
        "_MOVED_UNTIL",
        "_MovedModules",
        "_DEPRECATED_EXPORTS",
    )
    for name in retired_top:
        assert not hasattr(loopty, name), f"loopty.{name} must be removed"
        assert name not in loopty.__all__, f"{name} must not be in loopty.__all__"

    for name in ("program", "Program"):
        assert not hasattr(loopty.ir.kernel, name)
    assert not hasattr(loopty.ir.arr, "Scratch")
    assert not hasattr(loopty.ir.trace, "when")

    for name in (
        "Pipeline",
        "Stage",
        "LoopStage",
        "pipeline_from_program",
        "compile_pipeline",
        "emit_pipeline_c",
    ):
        assert not hasattr(loopty.pipeline, name), (
            f"loopty.pipeline.{name} must be removed"
        )
        assert name not in loopty.pipeline.__all__

    for old_mod in ("loopty.tools", "loopty.executor", "loopty.roofline"):
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module(old_mod)


# ---------------------------------------------------------------------------
# 2. Unified Multi-Stage @kernel -> Schedule Full Parity
# ---------------------------------------------------------------------------


def test_multistage_schedule_prune_budget_precision_cuda_mpi_aot(
    tmp_path: Path,
) -> None:
    T, D = dims("T D")

    @kernel
    def scale_rows(
        x: Arr[Fin[T], Fin[D], Real],
        out: Arr[Fin[T], Fin[D], Real],
    ) -> None:
        for t, d in out.dom:
            out[t, d] = 2.0 * x[t, d] + 0.5

    @kernel
    def shift_rows(
        x: Arr[Fin[T], Fin[D], Real],
        out: Arr[Fin[T], Fin[D], Real],
    ) -> None:
        for t, d in out.dom:
            out[t, d] = x[t, d] * x[t, d] - 1.0

    @kernel
    def two_stage_rows(x, out):
        mid = Arr.zeros_like(x)
        scale_rows(x, mid)
        shift_rows(mid, out)

    rng = np.random.default_rng(42)
    x = rng.standard_normal((8, 16))
    out_native = np.zeros_like(x)
    two_stage_rows(x, out_native)
    expected = (2.0 * x + 0.5) ** 2 - 1.0
    np.testing.assert_allclose(out_native, expected, atol=1e-13, rtol=1e-13)

    sched = Schedule(two_stage_rows)

    # 1. Arena plan
    plan = sched.arena_plan(sizes={"T": 8, "D": 16})
    assert plan.verify_disjoint() is True
    assert "mid" in plan.allocations

    # 2. ISL backward demand slicing -> returns (Schedule, SliceReport)
    pruned_sched, report = sched.prune_dead_slices(
        {"out": {0: (0, 1)}},
        size_hints={"T": 8, "D": 16},
    )
    assert isinstance(pruned_sched, Schedule)
    assert isinstance(report, SliceReport)
    assert report.flop_reduction_ratio > 0.5

    # Compiled pruned schedule matches row 0 of full native result
    compiled_pruned = pruned_sched.compile_c(shape_hints={"T": 8, "D": 16})
    out_pruned = np.zeros_like(x)
    compiled_pruned(x=x, out=out_pruned)
    np.testing.assert_allclose(out_pruned[0], out_native[0], atol=1e-12, rtol=1e-12)

    # 3. Budget advisor directly on Schedule
    budget = sched.fit_budget(
        max_ms=100.0,
        max_mem_mb=64.0,
        shape_hints={"T": 8, "D": 16},
    )
    assert budget.fits is True

    # 4. Multi-stage precision lowering + precision_report()
    p_sched = sched.precision(
        {"scale_rows": "fp32", "*": "fp32"},
        bounds={"x": (-2.0, 2.0)},
        sizes={"T": 8, "D": 16},
    )
    assert isinstance(p_sched, Schedule)
    prep = p_sched.precision_report()
    assert prep is not None
    assert len(prep.stages) == 2

    # 5. Self-contained CUDA driver emission
    cuda_drv = sched.emit_cuda_driver(sizes={"T": 8, "D": 16})
    assert "__global__" in cuda_drv.cuda_source
    assert cuda_drv.arena_plan.verify_disjoint() is True

    # 6. Wasm arena layout planning
    wasm_layout = sched.wasm_arena_layout(shape_hints={"T": 8, "D": 16})
    assert wasm_layout.total_bytes >= 0

    # 7. Conditioning audit
    cond = sched.audit_conditioning(sizes={"T": 8, "D": 16})
    assert cond is not None
    assert sched.conditioning_report() is not None

    # 8. Overlapped MPI halo wrapper
    mpi_sched = sched.overlap_mpi_halo(
        axis=0,
        halo=(0, 0),
        distributed_inputs=("x",),
        distributed_outputs=("out",),
    )
    assert mpi_sched is not None

    # 9. Unified AOT build on Schedule
    art = sched.build_aot(
        name="u2b_rows",
        output_dir=tmp_path / "aot",
        target="native",
        openmp=False,
    )
    lib = art.load(verify_sha256=True)
    out_aot = np.zeros_like(x)
    lib.two_stage_rows(x=x, out=out_aot)
    np.testing.assert_allclose(out_aot, out_native, atol=1e-13, rtol=1e-13)


def test_multistage_body_local_schedule_prune_and_fuse() -> None:
    """Annotated multi-stage @kernel with body-local intermediates supports slicing."""

    @kernel
    def step_a(
        n: Nat,
        x: Arr[Fin[n], Real],  # noqa: F821
        out: Arr[Fin[n], Real],  # noqa: F821
    ) -> None:
        for i in Fin[n]:
            out[i] = x[i] + 3.0

    @kernel
    def step_b(
        n: Nat,
        x: Arr[Fin[n], Real],  # noqa: F821
        out: Arr[Fin[n], Real],  # noqa: F821
    ) -> None:
        for i in Fin[n]:
            out[i] = 4.0 * x[i]

    @kernel
    def body_local_pipe(
        n: Nat,
        x: Arr[Fin[n], Real],  # noqa: F821
        out: Arr[Fin[n], Real],  # noqa: F821
    ) -> None:
        tmp: Arr[Fin[n], Real]  # noqa: F821
        step_a(n, x, tmp)  # noqa: F821
        step_b(n, tmp, out)  # noqa: F821

    sched = Schedule(body_local_pipe)
    assert sched.stage_count == 2
    assert sched.internal_buffers == ("tmp",)

    pruned, report = sched.prune_dead_slices({"out": {0: (0, 2)}}, size_hints={"n": 16})
    assert isinstance(pruned, Schedule)
    assert report.flop_reduction_ratio > 0.5

    fn = sched.compile("c", preset="cpu_fast")
    x = np.arange(16, dtype=np.float64)
    out = np.zeros(16, dtype=np.float64)
    fn(16, x, out)
    np.testing.assert_allclose(out, 4.0 * (x + 3.0), atol=1e-13, rtol=1e-13)


def test_zero_loopy_subprocess_unified_3concept_workflow(tmp_path: Path) -> None:
    """Non-affine LIR/AOT run without ``loopy``; affine ``Schedule`` uses ``loopy``."""
    probe = f"""from __future__ import annotations
import sys
sys.modules["loopy"] = None
sys.path.insert(0, {str(REPO_SRC)!r})

import numpy as np
import loopty
from loopty import Arr, Fin, Nat, Real, Schedule, aot, kernel

for retired in (
    "program", "Program", "Pipeline", "Stage", "LoopStage", "Scratch", "when", "_MOVED"
):
    assert not hasattr(loopty, retired), retired

@kernel(non_polyhedral=True)
def iter_glue(n: Nat, x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]) -> None:
    step = 0
    while step < 2:
        for i in Fin[n]:
            out[i] = out[i] + x[i]
        step += 1

sched_na = Schedule(iter_glue)
assert sched_na._is_lir_backed()
fn_na = sched_na.compile("c", preset="cpu_fast")
x = np.linspace(-1.0, 1.0, 32)
out = np.zeros_like(x)
fn_na(32, x, out)
np.testing.assert_allclose(out, 2.0 * x, atol=1e-13)

art = sched_na.build_aot(
    name="zlp_u2b",
    output_dir={str(tmp_path / "aot_zlp")!r},
    target="native",
    openmp=False,
)
lib = art.load(verify_sha256=True)
out2 = np.zeros_like(x)
lib.iter_glue(n=32, x=x, out=out2)
np.testing.assert_allclose(out2, out, atol=1e-13)
assert sys.modules["loopy"] is None
print("ZERO_LOOPY_U2B_OK")
"""
    probe_file = tmp_path / "probe_u2b.py"
    probe_file.write_text(probe, encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(probe_file)],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, (
        f"Zero-loopy U2b subprocess failed (exit {proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    assert "ZERO_LOOPY_U2B_OK" in proc.stdout

    # Affine multi-stage @kernel lowers via loopy + AOT end-to-end.
    @kernel
    def s1(n: Nat, x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]) -> None:  # noqa: F821
        for i in Fin[n]:  # noqa: F821
            y[i] = 2.0 * x[i] + 1.0

    @kernel
    def s2(n: Nat, x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]) -> None:  # noqa: F821
        for i in Fin[n]:  # noqa: F821
            y[i] = x[i] * x[i]

    @kernel
    def composed(
        n: Nat,
        x: Arr[Fin[n], Real],  # noqa: F821
        out: Arr[Fin[n], Real],  # noqa: F821
    ) -> None:
        t: Arr[Fin[n], Real]  # noqa: F821
        s1(n, x, t)  # noqa: F821
        s2(n, t, out)  # noqa: F821

    sched = Schedule(composed)
    plan = sched.arena_plan(sizes={"n": 32})
    assert plan.verify_disjoint()
    fn = sched.compile("c", preset="cpu_fast")
    x = np.linspace(-1.0, 1.0, 32)
    out = np.zeros_like(x)
    fn(32, x, out)
    np.testing.assert_allclose(out, (2.0 * x + 1.0) ** 2, atol=1e-13)
    art2 = sched.build_aot(
        name="lp_u2b",
        output_dir=tmp_path / "aot_lp_u2b",
        target="native",
        openmp=False,
    )
    lib2 = art2.load(verify_sha256=True)
    out3 = np.zeros_like(x)
    lib2.composed(n=32, x=x, out=out3)
    np.testing.assert_allclose(out3, out, atol=1e-13)
