"""Tests for PR-U7: portable autotuner (loopty.tune) and fused N-D einsum."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from dataclasses import dataclass

import numpy as np
import pytest
from lanky.ledger import Status
from lanky.prelude import Real

import loopty
from loopty import (
    Arr,
    Fin,
    Schedule,
    TuneCandidate,
    TuneResult,
    clear_tune_cache,
    device_fingerprint,
    kernel,
    tune,
)
from loopty.executor import emit_code
from loopty.launches import LaunchPlan
from loopty.stdlib import einsum as einsum_mod
from loopty.stdlib.einsum import (
    contract_nd,
    einsum_contract,
    make_separable_contract_kernel,
    schedule_separable_contract,
)


def _rand(rng: np.random.Generator, shape: tuple[int, ...], dtype) -> np.ndarray:
    dt = np.dtype(dtype)
    if np.issubdtype(dt, np.complexfloating):
        re = rng.standard_normal(shape)
        im = rng.standard_normal(shape)
        return (re + 1j * im).astype(dt)
    return rng.standard_normal(shape).astype(dt)


def _rel_err(got: np.ndarray, ref: np.ndarray) -> float:
    denom = max(float(np.linalg.norm(ref)), 1e-30)
    return float(np.linalg.norm(got - ref) / denom)


@pytest.fixture(scope="module")
def ocl_queue():
    cl = pytest.importorskip("pyopencl")
    try:
        ctx = cl.create_some_context(interactive=False)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"no OpenCL device available: {exc}")
    q = cl.CommandQueue(ctx)
    if not q.device.double_fp_config:
        pytest.skip("OpenCL device lacks binary64 support")
    return q


@pytest.fixture(scope="module")
def ocl_prof_queue():
    cl = pytest.importorskip("pyopencl")
    try:
        ctx = cl.create_some_context(interactive=False)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"no OpenCL device available: {exc}")
    q = cl.CommandQueue(
        ctx, properties=cl.command_queue_properties.PROFILING_ENABLE
    )
    if not q.device.double_fp_config:
        pytest.skip("OpenCL device lacks binary64 support")
    return q


# {{{ 0. Lazy import hygiene


def test_lazy_import_hygiene_for_tune_and_einsum() -> None:
    """Importing loopty, tune, or einsum imports no loopy/islpy/pyopencl."""
    probe = (
        "import sys, loopty, loopty.tune, loopty.stdlib.einsum; "
        "bad = [m for m in ('loopy', 'islpy', 'pyopencl') if m in sys.modules]; "
        "print(bad)"
    )
    res = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=True,
    )
    assert res.stdout.strip() == "[]"
    assert hasattr(loopty, "tune")
    assert hasattr(loopty, "TuneResult")
    assert hasattr(loopty, "TuneCandidate")
    assert einsum_mod.contract_nd is contract_nd


# }}}


# {{{ 1. Portable device_fingerprint


@dataclass
class _MockDevice:
    vendor: str
    name: str
    type: int
    max_compute_units: int
    max_work_group_size: int
    local_mem_size: int
    driver_version: str
    max_work_item_sizes: tuple[int, int, int] = (256, 256, 64)


def test_device_fingerprint_cpu_and_mock_opencl() -> None:
    fp_c1 = device_fingerprint(None)
    fp_c2 = device_fingerprint(None)
    assert fp_c1 == fp_c2
    assert fp_c1["backend"] == "c"
    assert fp_c1["key"].startswith("c:")
    assert "machine" in fp_c1 and "cpu_count" in fp_c1 and "system" in fp_c1

    gpu_a = _MockDevice(
        vendor="VendorA",
        name="Portable GPU X",
        type=4,  # CL_DEVICE_TYPE_GPU
        max_compute_units=32,
        max_work_group_size=1024,
        local_mem_size=49152,
        driver_version="1.2.3",
    )
    gpu_b = _MockDevice(
        vendor="VendorB",
        name="Portable GPU Y",
        type=4,
        max_compute_units=64,
        max_work_group_size=512,
        local_mem_size=32768,
        driver_version="2.0.0",
    )
    fp_a = device_fingerprint(gpu_a)
    fp_b = device_fingerprint(gpu_b)
    assert fp_a["backend"] == "opencl"
    assert fp_a["device_type"] == "GPU"
    assert fp_a["local_mem_size"] == 49152
    assert fp_a["key"].startswith("opencl:")
    assert fp_a["key"] != fp_b["key"]
    assert fp_a["key"] != fp_c1["key"]
    assert fp_a == device_fingerprint(gpu_a)


def test_device_fingerprint_real_opencl(ocl_queue) -> None:
    fp_q = device_fingerprint(ocl_queue)
    fp_d = device_fingerprint(ocl_queue.device)
    fp_c = device_fingerprint(ocl_queue.context)
    assert fp_q == fp_d == fp_c
    assert fp_q["backend"] == "opencl"
    assert fp_q["max_work_group_size"] >= 1
    assert fp_q["local_mem_size"] >= 0
    assert fp_q["key"].startswith("opencl:")


# }}}


# {{{ 2. Autotuner: tune(...) and Schedule.tune(...)


@kernel
def _vec_scale_add(
    x: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
    out: Arr[Fin[n], Real],  # noqa: F821
):
    for i in out.dom:
        out[i] += 2.0 * x[i] + y[i]


@kernel
def _vec_wrong_answer(
    x: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
    out: Arr[Fin[n], Real],  # noqa: F821
):
    for i in out.dom:
        out[i] += 3.0 * x[i] + y[i]


@kernel
def _dep_prefix(
    x: Arr[Fin[n], Real],  # noqa: F821
    out: Arr[Fin[n], Real],  # noqa: F821
):
    for i in out.dom:
        out[i] = x[i] + (out[i - 1] if i > 0 else 0.0)


def test_schedule_tune_host_grid_and_no_input_mutation(tmp_path) -> None:
    clear_tune_cache()
    rng = np.random.default_rng(7)
    x = rng.standard_normal(512)
    y = rng.standard_normal(512)
    out_init = rng.standard_normal(512)
    out_snapshot = out_init.copy()

    base = Schedule(_vec_scale_add, target="c")

    def transform(s: Schedule, tile: int, par: bool) -> Schedule:
        out_s = s.split(_vec_scale_add.i, tile)
        if par:
            out_s = out_s.parallel(_vec_scale_add.i.outer)
        return out_s

    res = base.tune(
        transform,
        {"x": x, "y": y, "out": out_init},
        candidates={"tile": [8, 16, 32], "par": [False, True]},
        warmup=1,
        repeat=3,
        cache_dir=tmp_path,
    )
    assert isinstance(res, TuneResult)
    assert res.cache_hit is False
    assert len(res.entries) == 6
    assert all(isinstance(e, TuneCandidate) for e in res.entries)
    assert all(e.status == "ok" for e in res.entries)
    assert res.best_ms is not None and res.best_ms >= 0.0
    assert res.device_key.startswith("c:")
    # Caller inputs must NEVER be mutated (even for += kernels!).
    np.testing.assert_array_equal(out_init, out_snapshot)

    # Check best_schedule produces exact answer on fresh copy.
    out_run = out_init.copy()
    res.best_schedule.compiled()(x=x, y=y, out=out_run)
    np.testing.assert_allclose(out_run, out_snapshot + 2.0 * x + y, rtol=1e-13)

    # Verify to_markdown() and to_json() outputs.
    md = res.to_markdown()
    assert "Loopty Autotune Result" in md
    assert "| # | Params | Status | Median (ms) |" in md
    parsed = json.loads(res.to_json())
    assert parsed["best_params"] == res.best_params
    assert parsed["device_key"] == res.device_key
    assert len(parsed["entries"]) == 6

    # Disk JSON cache file must exist.
    json_files = list(tmp_path.glob("tune_*.json"))
    assert len(json_files) == 1

    # Clear ONLY in-memory cache so next call MUST hit disk JSON cache!
    clear_tune_cache(memory_only=True)
    t0 = time.perf_counter()
    res_disk = base.tune(
        transform,
        {"x": x, "y": y, "out": out_init},
        candidates={"tile": [8, 16, 32], "par": [False, True]},
        warmup=1,
        repeat=3,
        cache_dir=tmp_path,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1e3
    assert res_disk.cache_hit is True
    assert res_disk.best_params == res.best_params
    assert elapsed_ms < 500.0  # fast reconstruction without any compile/benchmark

    # Second hit comes straight from in-memory cache in < 1 ms!
    t1 = time.perf_counter()
    res_mem = base.tune(
        transform,
        {"x": x, "y": y, "out": out_init},
        candidates={"tile": [8, 16, 32], "par": [False, True]},
        warmup=1,
        repeat=3,
        cache_dir=tmp_path,
    )
    mem_ms = (time.perf_counter() - t1) * 1e3
    assert res_mem.cache_hit is True
    assert mem_ms < 5.0

    # Clear disk cache and verify cache miss.
    removed = clear_tune_cache(tmp_path)
    assert removed == 1
    assert list(tmp_path.glob("tune_*.json")) == []


def test_tune_invalid_candidate_and_parity_mismatch() -> None:
    clear_tune_cache()
    rng = np.random.default_rng(11)
    x = rng.standard_normal(64)
    y = rng.standard_normal(64)
    out = np.zeros(64)

    # 1. Invalid candidate (IllegalCast or ValueError) is recorded, never crashes sweep.
    base_dep = Schedule(_dep_prefix, target="c")

    def dep_transform(s: Schedule, mode: str) -> Schedule:
        if mode == "illegal_parallel":
            return s.parallel(_dep_prefix.i)  # raises IllegalCast!
        if mode == "bad_split":
            return s.split(_dep_prefix.i, 0)  # raises ValueError!
        return s

    res_inv = base_dep.tune(
        dep_transform,
        {"x": x, "out": out},
        candidates=[
            {"mode": "illegal_parallel"},
            {"mode": "bad_split"},
            {"mode": "seq"},
        ],
        warmup=0,
        repeat=2,
        use_cache=False,
    )
    statuses = {e.params["mode"]: e.status for e in res_inv.entries}
    assert statuses["illegal_parallel"] == "invalid"
    assert statuses["bad_split"] == "invalid"
    assert statuses["seq"] == "ok"
    assert res_inv.best_params == {"mode": "seq"}
    illegal_entry = next(
        e for e in res_inv.entries if e.params["mode"] == "illegal_parallel"
    )
    assert illegal_entry.error and "IllegalCast" in illegal_entry.error

    # 2. Parity mismatch rejection using (label, Schedule) pairs!
    good_s = Schedule(_vec_scale_add, target="c")
    bad_s = Schedule(_vec_wrong_answer, target="c")
    tiled_good = Schedule(_vec_scale_add, target="c").split(_vec_scale_add.i, 16)

    res_mis = tune(
        None,
        {"x": x, "y": y, "out": out},
        candidates=[("good", good_s), ("wrong", bad_s), ("tiled", tiled_good)],
        warmup=0,
        repeat=2,
        verify=True,
        use_cache=False,
    )
    by_label = {e.params["label"]: e for e in res_mis.entries}
    assert by_label["good"].status == "ok"
    assert by_label["wrong"].status == "mismatch"
    assert (
        by_label["wrong"].max_abs_err is not None
        and by_label["wrong"].max_abs_err > 0.1
    )
    assert by_label["tiled"].status == "ok"
    assert res_mis.best_params["label"] in ("good", "tiled")


def test_tune_opencl_with_profiling_and_invalid_wg(ocl_prof_queue, tmp_path) -> None:
    import pyopencl.array as ca

    clear_tune_cache()
    rng = np.random.default_rng(19)
    n = 256
    x_h = rng.standard_normal(n)
    y_h = rng.standard_normal(n)
    out_h = rng.standard_normal(n)
    x_d = ca.to_device(ocl_prof_queue, x_h)
    y_d = ca.to_device(ocl_prof_queue, y_h)
    out_d = ca.to_device(ocl_prof_queue, out_h.copy())

    base = Schedule(_vec_scale_add, target="opencl")

    def transform(s: Schedule, cfg: dict) -> Schedule:
        wg = cfg["wg"]
        if wg == 1:
            return s.on_groups(_vec_scale_add.i)
        return (
            s.split(_vec_scale_add.i, wg)
            .on_groups(_vec_scale_add.i.outer)
            .on_items(_vec_scale_add.i.inner)
        )

    # Include an absurd work-group size (1048576) to verify safe invalid handling!
    res = base.tune(
        transform,
        {"x": x_d, "y": y_d, "out": out_d},
        candidates={"wg": [1, 8, 32, 1048576]},
        queue=ocl_prof_queue,
        warmup=1,
        repeat=3,
        cache_dir=tmp_path,
    )
    assert res.cache_hit is False
    assert res.device_key.startswith("opencl:")
    by_wg = {e.params["wg"]: e for e in res.entries}
    assert by_wg[1].status == "ok"
    assert by_wg[8].status == "ok"
    assert by_wg[1048576].status == "invalid"
    # Caller's device out_d was not mutated!
    np.testing.assert_allclose(out_d.get(), out_h, rtol=0, atol=0)

    # Cache hit on OpenCL
    clear_tune_cache(memory_only=True)
    res2 = base.tune(
        transform,
        {"x": x_d, "y": y_d, "out": out_d},
        candidates={"wg": [1, 8, 32, 1048576]},
        queue=ocl_prof_queue,
        warmup=1,
        repeat=3,
        cache_dir=tmp_path,
    )
    assert res2.cache_hit is True
    assert res2.best_params == res.best_params


# }}}


# {{{ 3. Verified Fused N-D Separable Tensor Contraction (schedule_separable_contract)


@pytest.mark.parametrize(
    ("shape_in", "shape_out", "dtype"),
    [
        ((4, 4), (6, 5), np.float64),
        ((6, 6), (8, 8), np.complex128),
    ],
)
def test_2d_fused_local_schedule_verified_and_opencl(
    ocl_queue, shape_in, shape_out, dtype
) -> None:
    import pyopencl.array as ca

    prog = make_separable_contract_kernel(2, accumulate=False)
    sched = schedule_separable_contract(
        prog,
        ndim=2,
        shape_in=shape_in,
        shape_out=shape_out,
        dtype_work=dtype,
        device="gpu",
    )
    assert isinstance(sched, Schedule)
    facts = sched.facts()
    assert not any(f.status is Status.REFUTED for f in facts)
    code = emit_code(sched)
    assert code.count("__kernel void") == 1
    assert "__local" in code
    assert "barrier(CLK_LOCAL_MEM_FENCE)" in code

    rng = np.random.default_rng(101)
    B = 12
    x = _rand(rng, (B, *shape_in), dtype)
    a0 = _rand(rng, (shape_out[0], shape_in[0]), dtype)
    a1 = _rand(rng, (shape_out[1], shape_in[1]), dtype)
    out_d = ca.empty(ocl_queue, (B, *shape_out), dtype=dtype)
    sched.compiled(ocl_queue)(
        x=ca.to_device(ocl_queue, x),
        a0=ca.to_device(ocl_queue, a0),
        a1=ca.to_device(ocl_queue, a1),
        out=out_d,
    )
    ref = np.einsum("bij,pi,qj->bpq", x, a0, a1)
    assert _rel_err(out_d.get(), ref) < 1e-13


@pytest.mark.parametrize(
    ("shape_in", "shape_out", "dtype"),
    [
        ((4, 4, 4), (6, 6, 6), np.float64),
        ((8, 8, 8), (8, 8, 8), np.float64),
        ((4, 4, 4), (6, 6, 6), np.complex128),
    ],
)
def test_3d_fused_local_schedule_verified_and_opencl(
    ocl_queue, shape_in, shape_out, dtype
) -> None:
    """Verify 3D fused __local codegen, 0 REFUTED obligations, and <1e-13 rel err."""
    import pyopencl.array as ca

    prog = make_separable_contract_kernel(3, accumulate=False)
    sched = schedule_separable_contract(
        prog,
        ndim=3,
        shape_in=shape_in,
        shape_out=shape_out,
        dtype_work=dtype,
        device="gpu",
    )
    assert isinstance(sched, Schedule)
    facts = sched.facts()
    assert not any(f.status is Status.REFUTED for f in facts)
    code = emit_code(sched)
    assert code.count("__kernel void") == 1
    assert "__local" in code
    assert code.count("barrier(CLK_LOCAL_MEM_FENCE)") == 2

    rng = np.random.default_rng(202)
    B = 16
    x = _rand(rng, (B, *shape_in), dtype)
    a0 = _rand(rng, (shape_out[0], shape_in[0]), dtype)
    a1 = _rand(rng, (shape_out[1], shape_in[1]), dtype)
    a2 = _rand(rng, (shape_out[2], shape_in[2]), dtype)
    out_d = ca.empty(ocl_queue, (B, *shape_out), dtype=dtype)
    sched.compiled(ocl_queue)(
        x=ca.to_device(ocl_queue, x),
        a0=ca.to_device(ocl_queue, a0),
        a1=ca.to_device(ocl_queue, a1),
        a2=ca.to_device(ocl_queue, a2),
        out=out_d,
    )
    ref = np.einsum("bijk,pi,qj,rk->bpqr", x, a0, a1, a2)
    assert _rel_err(out_d.get(), ref) < 1e-13


def test_3d_large_mode_fallback_and_wg_clamping(ocl_queue) -> None:
    """Large modes (e.g. m=24 complex128) fall back to a verified LaunchPlan."""
    import pyopencl.array as ca

    prog = make_separable_contract_kernel(3, accumulate=False)

    # 1. Huge 3D complex128 (24^3) exceeds 32 KiB cap -> 3-phase LaunchPlan.
    plan_huge = schedule_separable_contract(
        prog,
        ndim=3,
        shape_in=(24, 24, 24),
        shape_out=(24, 24, 24),
        dtype_work=np.complex128,
        device="gpu",
    )
    assert isinstance(plan_huge, LaunchPlan)
    assert len(plan_huge.launches) == 3
    assert not any(f.status is Status.REFUTED for f in plan_huge.facts())

    # 2. Small local_mem_size GPU mock triggers LaunchPlan fallback and runs on PoCL.
    tiny_lmem_gpu = _MockDevice(
        vendor="Test",
        name="TinyLocalGPU",
        type=4,
        max_compute_units=8,
        max_work_group_size=128,
        local_mem_size=256,  # 128 B budget -> forces fallback on (4,4,4)->(6,6,6)
        driver_version="1.0",
    )
    plan_fb = schedule_separable_contract(
        prog,
        ndim=3,
        shape_in=(4, 4, 4),
        shape_out=(6, 6, 6),
        dtype_work=np.float64,
        device="auto",
        cl_device=tiny_lmem_gpu,
    )
    assert isinstance(plan_fb, LaunchPlan)
    assert len(plan_fb.launches) == 3
    assert not any(f.status is Status.REFUTED for f in plan_fb.facts())

    rng = np.random.default_rng(303)
    B = 4
    x = _rand(rng, (B, 4, 4, 4), np.float64)
    a0 = _rand(rng, (6, 4), np.float64)
    a1 = _rand(rng, (6, 4), np.float64)
    a2 = _rand(rng, (6, 4), np.float64)
    out_d = ca.empty(ocl_queue, (B, 6, 6, 6), dtype=np.float64)
    plan_fb.compiled(ocl_queue)(
        x=ca.to_device(ocl_queue, x),
        a0=ca.to_device(ocl_queue, a0),
        a1=ca.to_device(ocl_queue, a1),
        a2=ca.to_device(ocl_queue, a2),
        out=out_d,
    )
    ref = np.einsum("bijk,pi,qj,rk->bpqr", x, a0, a1, a2)
    assert _rel_err(out_d.get(), ref) < 1e-13

    # 3. Tight max_work_group_size mock GPU clamps local_size automatically!
    tight_wg_gpu = _MockDevice(
        vendor="Test",
        name="SmallWGGPU",
        type=4,
        max_compute_units=8,
        max_work_group_size=4,
        local_mem_size=65536,
        driver_version="1.0",
        max_work_item_sizes=(4, 4, 4),
    )
    clamped = schedule_separable_contract(
        prog,
        ndim=3,
        shape_in=(6, 6, 6),
        shape_out=(6, 6, 6),
        dtype_work=np.float64,
        device="auto",
        cl_device=tight_wg_gpu,
    )
    assert isinstance(clamped, Schedule)
    code_clamped = emit_code(clamped)
    assert "__local" in code_clamped
    assert "reqd_work_group_size(4, 1, 1)" in code_clamped
    assert not any(f.status is Status.REFUTED for f in clamped.facts())


# }}}


# {{{ 4. High-level contract_nd & einsum_contract (host C and OpenCL)


@pytest.mark.parametrize(
    ("tx", "tf", "tol"),
    [
        (np.float64, np.float64, 1e-13),
        (np.float32, np.float32, 1e-5),
        (np.complex128, np.complex128, 1e-13),
        (np.complex64, np.complex64, 1e-5),
        (np.float64, np.complex128, 1e-13),  # p2pw: real charges x complex exp
        (np.complex128, np.float64, 1e-13),  # pw2p: complex modes x real interp
    ],
)
@pytest.mark.parametrize("accumulate", [False, True])
def test_contract_nd_1d_2d_3d_host_c(tx, tf, tol, accumulate) -> None:
    rng = np.random.default_rng(404)
    tout = np.result_type(tx, tf)

    # 1D
    x1 = _rand(rng, (5, 4), tx)
    a0 = _rand(rng, (6, 4), tf)
    ref1 = np.einsum("bi,pi->bp", x1, a0)
    if accumulate:
        out1 = _rand(rng, (5, 6), tout)
        expected1 = out1 + ref1
        got1 = contract_nd(x1, (a0,), out=out1, accumulate=True)
        assert got1 is out1
    else:
        expected1 = ref1
        got1 = contract_nd(x1, (a0,), accumulate=False)
    assert got1.dtype == tout
    assert _rel_err(got1, expected1) < tol

    # 2D
    x2 = _rand(rng, (4, 4, 5), tx)
    f0 = _rand(rng, (6, 4), tf)
    f1 = _rand(rng, (3, 5), tf)
    ref2 = np.einsum("bij,pi,qj->bpq", x2, f0, f1)
    if accumulate:
        out2 = _rand(rng, (4, 6, 3), tout)
        expected2 = out2 + ref2
        got2 = contract_nd(x2, (f0, f1), out=out2, accumulate=True)
        assert got2 is out2
    else:
        expected2 = ref2
        got2 = contract_nd(x2, (f0, f1), accumulate=False)
    assert got2.dtype == tout
    assert _rel_err(got2, expected2) < tol

    # 3D
    x3 = _rand(rng, (3, 4, 3, 5), tx)
    g0 = _rand(rng, (5, 4), tf)
    g1 = _rand(rng, (4, 3), tf)
    g2 = _rand(rng, (3, 5), tf)
    ref3 = np.einsum("bijk,pi,qj,rk->bpqr", x3, g0, g1, g2)
    if accumulate:
        out3 = _rand(rng, (3, 5, 4, 3), tout)
        expected3 = out3 + ref3
        got3 = contract_nd(x3, (g0, g1, g2), out=out3, accumulate=True)
        assert got3 is out3
    else:
        expected3 = ref3
        got3 = contract_nd(x3, (g0, g1, g2), accumulate=False)
    assert got3.dtype == tout
    assert _rel_err(got3, expected3) < tol


@pytest.mark.parametrize(
    ("tx", "tf", "tol"),
    [
        (np.float64, np.float64, 1e-13),
        (np.float32, np.float32, 1e-5),
        (np.complex128, np.complex128, 1e-13),
        (np.float64, np.complex128, 1e-13),
        (np.complex128, np.float64, 1e-13),
    ],
)
@pytest.mark.parametrize("fused", ["auto", True, False])
def test_contract_nd_opencl_fused_and_unfused(ocl_queue, tx, tf, tol, fused) -> None:
    import pyopencl.array as ca

    rng = np.random.default_rng(505)
    tout = np.result_type(tx, tf)
    x = _rand(rng, (6, 4, 4, 4), tx)
    a0 = _rand(rng, (5, 4), tf)
    a1 = _rand(rng, (6, 4), tf)
    a2 = _rand(rng, (5, 4), tf)

    x_d = ca.to_device(ocl_queue, x)
    a0_d = ca.to_device(ocl_queue, a0)
    a1_d = ca.to_device(ocl_queue, a1)
    a2_d = ca.to_device(ocl_queue, a2)

    # accumulate=False
    got_d = contract_nd(x_d, (a0_d, a1_d, a2_d), queue=ocl_queue, fused=fused)
    ref = np.einsum("bijk,pi,qj,rk->bpqr", x, a0, a1, a2)
    assert got_d.dtype == tout
    assert _rel_err(got_d.get(), ref) < tol

    # accumulate=True in-place
    init_h = _rand(rng, (6, 5, 6, 5), tout)
    out_d = ca.to_device(ocl_queue, init_h.copy())
    ret = contract_nd(
        x_d,
        (a0_d, a1_d, a2_d),
        out=out_d,
        accumulate=True,
        queue=ocl_queue,
        fused=fused,
    )
    assert ret is out_d
    assert _rel_err(out_d.get(), init_h + ref) < tol


def test_contract_nd_identity_axes_unbatched_and_empty_host() -> None:
    rng = np.random.default_rng(606)
    x = _rand(rng, (4, 3, 5, 4), np.float64)
    a0 = _rand(rng, (6, 3), np.float64)
    a1 = _rand(rng, (4, 5), np.float64)
    a2 = _rand(rng, (7, 4), np.float64)

    # Host C: None on middle axis, first axis, last axis, and all None
    np.testing.assert_allclose(
        contract_nd(x, (a0, None, a2)),
        np.einsum("bijk,pi,rk->bpjr", x, a0, a2),
        rtol=1e-13,
        atol=1e-13,
    )
    np.testing.assert_allclose(
        contract_nd(x, (None, a1, a2)),
        np.einsum("bijk,qj,rk->biqr", x, a1, a2),
        rtol=1e-13,
        atol=1e-13,
    )
    np.testing.assert_allclose(
        contract_nd(x, (a0, a1, None)),
        np.einsum("bijk,pi,qj->bpqk", x, a0, a1),
        rtol=1e-13,
        atol=1e-13,
    )
    np.testing.assert_allclose(
        contract_nd(x, (None, None, None)), x, rtol=0, atol=0
    )

    # Host C unfused fallback path (fused=False)
    np.testing.assert_allclose(
        contract_nd(x, (a0, a1, a2), fused=False),
        np.einsum("bijk,pi,qj,rk->bpqr", x, a0, a1, a2),
        rtol=1e-13,
        atol=1e-13,
    )

    # Unbatched 2D & 3D
    u2 = _rand(rng, (3, 5), np.float64)
    np.testing.assert_allclose(
        contract_nd(u2, (a0, a1)),
        np.einsum("ij,pi,qj->pq", u2, a0, a1),
        rtol=1e-13,
        atol=1e-13,
    )
    u3 = _rand(rng, (3, 5, 4), np.float64)
    np.testing.assert_allclose(
        contract_nd(u3, (a0, a1, a2)),
        np.einsum("ijk,pi,qj,rk->pqr", u3, a0, a1, a2),
        rtol=1e-13,
        atol=1e-13,
    )

    # Empty batch B=0
    x_empty = np.empty((0, 3, 5), dtype=np.float64)
    res_empty = contract_nd(x_empty, (a0, a1))
    assert res_empty.shape == (0, 6, 4)


def test_contract_nd_identity_axes_opencl(ocl_queue) -> None:
    import pyopencl.array as ca

    rng = np.random.default_rng(607)
    x = _rand(rng, (4, 3, 5, 4), np.float64)
    a0 = _rand(rng, (6, 3), np.float64)
    a2 = _rand(rng, (7, 4), np.float64)
    init = _rand(rng, (4, 6, 5, 7), np.float64)
    out_d = ca.to_device(ocl_queue, init.copy())
    contract_nd(
        ca.to_device(ocl_queue, x),
        (ca.to_device(ocl_queue, a0), None, ca.to_device(ocl_queue, a2)),
        out=out_d,
        accumulate=True,
    )
    np.testing.assert_allclose(
        out_d.get(),
        init + np.einsum("bijk,pi,rk->bpjr", x, a0, a2),
        rtol=1e-13,
        atol=1e-13,
    )


def test_einsum_contract_patterns_and_errors_host() -> None:
    rng = np.random.default_rng(707)
    x3 = _rand(rng, (5, 4, 3, 4), np.float64)
    a0 = _rand(rng, (6, 4), np.complex128)
    a1 = _rand(rng, (5, 3), np.complex128)
    a2 = _rand(rng, (4, 4), np.complex128)

    # 3D batched mixed dtype on host C
    got3 = einsum_contract("bijk,pi,qj,rk->bpqr", x3, a0, a1, a2)
    ref3 = np.einsum("bijk,pi,qj,rk->bpqr", x3, a0, a1, a2)
    assert _rel_err(got3, ref3) < 1e-13

    # 2D batched, factors-first ordering, skipped middle axis, unbatched
    x2 = _rand(rng, (7, 4, 3), np.float64)
    got2 = einsum_contract("bij,pi,qj->bpq", x2, a0, a1)
    assert _rel_err(got2, np.einsum("bij,pi,qj->bpq", x2, a0, a1)) < 1e-13

    got2_rev = einsum_contract("pi,qj,bij->bpq", a0, a1, x2)
    assert _rel_err(got2_rev, np.einsum("pi,qj,bij->bpq", a0, a1, x2)) < 1e-13

    got_skip = einsum_contract("bijk,pi,rk->bpjr", x3, a0, a2)
    assert _rel_err(got_skip, np.einsum("bijk,pi,rk->bpjr", x3, a0, a2)) < 1e-13

    # Unsupported / non-separable einsum specs must raise clear ValueError.
    for bad_spec, ops in [
        ("bij,pi,qj", (x2, a0, a1)),  # missing '->'
        ("bij,bjk->bik", (x2, x2)),  # batched matmul (two rank-3 tensors)
        ("ii,ij->j", (a0, a0)),  # repeated index
        ("bij,pi,qj->bqp", (x2, a0, a1)),  # output axis permutation
        ("ij,jk,kl->il", (a0, a1, a2)),  # chained matrix product
    ]:
        with pytest.raises(ValueError):
            einsum_contract(bad_spec, *ops)


def test_einsum_contract_opencl_transposed_factors(ocl_queue) -> None:
    import pyopencl.array as ca

    rng = np.random.default_rng(708)
    x3 = _rand(rng, (5, 4, 3, 4), np.float64)
    a0 = _rand(rng, (6, 4), np.complex128)
    a1 = _rand(rng, (5, 3), np.complex128)
    a2 = _rand(rng, (4, 4), np.complex128)
    ref3 = np.einsum("bijk,pi,qj,rk->bpqr", x3, a0, a1, a2)

    got3_t = einsum_contract(
        "bijk,ip,jq,kr->bpqr",
        ca.to_device(ocl_queue, x3),
        ca.to_device(ocl_queue, np.ascontiguousarray(a0.T)),
        ca.to_device(ocl_queue, np.ascontiguousarray(a1.T)),
        ca.to_device(ocl_queue, np.ascontiguousarray(a2.T)),
        queue=ocl_queue,
    )
    assert _rel_err(got3_t.get(), ref3) < 1e-13


# }}}
