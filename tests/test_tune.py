"""Tests for the portable autotuner (``loopty.perf.tools.tune``) and cache bounds."""

from __future__ import annotations

import functools
import importlib
import json
import subprocess
import sys
import time
from dataclasses import dataclass

import numpy as np
import pytest
from lanky.prelude import Real

from loopty import Arr, Const, DType, Fin, Schedule, kernel
from loopty.backends.compiled import (
    _DEVICE_PREFERRED_WG_MULTIPLE,
    PolymorphicCompiled,
    _device_cache_key,
    _preferred_wg_multiple,
)
from loopty.perf.tools import (
    TuneCandidate,
    TuneResult,
    clear_tune_cache,
    device_fingerprint,
    tune,
)

tune_mod = importlib.import_module("loopty.perf.tools.tune")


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


def test_lazy_import_hygiene_for_tune() -> None:
    """Importing loopty and loopty.perf.tools.tune imports no loopy/islpy/pyopencl."""
    probe = (
        "import sys, loopty, loopty.perf.tools, loopty.perf.tools.tune; "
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
    assert hasattr(tune_mod, "tune")
    assert hasattr(tune_mod, "TuneResult")
    assert hasattr(tune_mod, "TuneCandidate")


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
    version: str = "OpenCL 3.0"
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


def test_device_fingerprint_real_opencl(ocl_prof_queue) -> None:
    fp_q = device_fingerprint(ocl_prof_queue)
    fp_d = device_fingerprint(ocl_prof_queue.device)
    fp_c = device_fingerprint(ocl_prof_queue.context)
    assert fp_q == fp_d == fp_c
    assert fp_q["backend"] == "opencl"
    assert fp_q["max_work_group_size"] >= 1
    assert fp_q["local_mem_size"] >= 0
    assert fp_q["key"].startswith("opencl:")


# }}}


# {{{ 2. Autotuner: loopty.perf.tools.tune(...)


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


def test_tune_host_grid_cache_and_no_input_mutation(tmp_path) -> None:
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

    factory = functools.partial(transform, base)

    res = tune(
        factory,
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
    res_disk = tune(
        factory,
        {"x": x, "y": y, "out": out_init},
        candidates={"tile": [8, 16, 32], "par": [False, True]},
        warmup=1,
        repeat=3,
        cache_dir=tmp_path,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1e3
    assert res_disk.cache_hit is True
    assert res_disk.best_params == res.best_params
    assert elapsed_ms < 500.0

    # Second hit comes straight from in-memory cache in < 50 ms!
    t1 = time.perf_counter()
    res_mem = tune(
        factory,
        {"x": x, "y": y, "out": out_init},
        candidates={"tile": [8, 16, 32], "par": [False, True]},
        warmup=1,
        repeat=3,
        cache_dir=tmp_path,
    )
    mem_ms = (time.perf_counter() - t1) * 1e3
    assert res_mem.cache_hit is True
    assert mem_ms < 50.0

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

    res_inv = tune(
        functools.partial(dep_transform, base_dep),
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


def test_tune_compare_outputs_respects_tolerance_exactness() -> None:
    ref = {"y": np.array([1.0, 2.0, 3.0], dtype=np.float64)}
    tiny_diff = {"y": np.array([1.0, 2.0 + 1e-13, 3.0], dtype=np.float64)}
    # Exactness "exact" rejects even 1e-13 difference; "reassoc" accepts it.
    ok_exact, _, _ = tune_mod._compare_outputs(
        tiny_diff, ref, exactness_by_name={"y": "exact"}
    )
    ok_reassoc, _, _ = tune_mod._compare_outputs(
        tiny_diff, ref, exactness_by_name={"y": "reassoc"}
    )
    assert ok_exact is False
    assert ok_reassoc is True


def test_tune_memory_cache_is_bounded_lru() -> None:
    clear_tune_cache(memory_only=True)
    cap = tune_mod._MEMORY_CACHE_MAX
    for i in range(cap + 20):
        tune_mod._memory_cache_put(("__test__", f"k{i}"), {"i": i})
    assert len(tune_mod._MEMORY_CACHE) == cap
    # Oldest entries were evicted, newest retained.
    assert tune_mod._memory_cache_get(("__test__", "k0")) is None
    assert tune_mod._memory_cache_get(("__test__", f"k{cap + 19}")) == {"i": cap + 19}
    clear_tune_cache(memory_only=True)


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

    factory = functools.partial(transform, base)

    # Include an absurd work-group size (1048576) to verify safe invalid handling!
    res = tune(
        factory,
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
    res2 = tune(
        factory,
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


# {{{ 3. Compiled cache key portability & LRU cap


def test_device_preferred_wg_multiple_uses_portable_key() -> None:
    dev1 = _MockDevice(
        vendor="TestVendor",
        name="UnitTestGPU",
        type=4,
        max_compute_units=8,
        max_work_group_size=512,
        local_mem_size=32768,
        driver_version="1.0",
        version="OpenCL 3.0",
    )
    dev2 = _MockDevice(
        vendor="TestVendor",
        name="UnitTestGPU",
        type=4,
        max_compute_units=8,
        max_work_group_size=512,
        local_mem_size=32768,
        driver_version="1.0",
        version="OpenCL 3.0",
    )
    key = _device_cache_key(dev1)
    assert key == ("TestVendor", "UnitTestGPU", "OpenCL 3.0", 512)
    assert _device_cache_key(dev2) == key
    _DEVICE_PREFERRED_WG_MULTIPLE[key] = 32
    try:
        # Different Python object (and no int_ptr) hits the same portable key.
        assert _preferred_wg_multiple(dev2) == 32
    finally:
        _DEVICE_PREFERRED_WG_MULTIPLE.pop(key, None)


def test_polymorphic_compiled_cache_is_bounded() -> None:
    T = DType("T", default=Real, kind="inexact")

    @kernel
    def _scale_c(
        x: Arr[Fin[n], T],  # noqa: F821
        y: Arr[Fin[n], T],  # noqa: F821
        *,
        k: Const[int] = 1,
    ):
        for i in y.dom:
            y[i] = k * x[i]

    poly = Schedule(_scale_c, target="c").compiled()
    assert isinstance(poly, PolymorphicCompiled)
    assert poly._cache_max == 256
    # Use a small cap to verify LRU eviction cleanly without compiling 260 kernels.
    poly._cache_max = 2
    x = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    for k in (1, 2, 3):
        y = np.zeros_like(x)
        poly(x=x, y=y, k=k)
        np.testing.assert_allclose(y, k * x)
    assert len(poly._cache) == 2


# }}}
