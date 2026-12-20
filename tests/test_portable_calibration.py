# ruff: noqa: F821
"""Tests for portable multi-probe hardware calibration (v2) and ``loopty calibrate``."""

from __future__ import annotations

import getpass
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from loopty import (
    Arr,
    CalibratedDevice,
    Fin,
    Schedule,
    analyze_roofline,
    calibrate_device,
    kernel,
    reduce_sum,
)
from loopty.cli import build_parser, main
from loopty.roofline import HardwareProfile


def _assert_neutral_json_text(raw: str, *forbidden_paths: Path | str) -> None:
    """Assert RFC-8259 JSON neutrality with zero private hostnames/usernames/paths."""
    # Strict RFC-8259 check: NaN/Infinity must not appear
    data = json.loads(raw)
    json.dumps(data, allow_nan=False)

    for fp in forbidden_paths:
        s = str(fp)
        if len(s) >= 3:
            assert s not in raw, f"private path {s!r} leaked into JSON"

    home = os.path.expanduser("~")
    if len(home) > 1:
        assert home not in raw, f"home path {home!r} leaked into JSON"

    host = socket.gethostname()
    if len(host) >= 4:
        assert host not in raw, f"hostname {host!r} leaked into JSON"

    try:
        user = getpass.getuser()
    except Exception:  # noqa: BLE001
        user = ""
    if len(user) >= 4 and user not in ("root", "user", "test", "ci"):
        assert user not in raw, f"username {user!r} leaked into JSON"


# {{{ 1. Live CPU full & standard calibration + NumPy fallback


def test_live_cpu_full_calibration_probes_and_cache(tmp_path: Path) -> None:
    """Live CPU 'full' suite measures multi-precision, sweep, latency, topology."""
    t0 = time.perf_counter()
    dev = calibrate_device(
        "c", suite="full", cache=True, force=True, cache_dir=tmp_path
    )
    elapsed = time.perf_counter() - t0
    assert elapsed < 15.0

    # Core fields
    assert dev.target == "c"
    assert dev.device_label.startswith("host-c-")
    assert dev.dram_bw_gbs > 0.0
    assert dev.l1_bw_gbs > 0.0
    assert dev.compute_gflops > 0.0
    assert dev.launch_overhead_us >= 0.0
    assert dev.ridge_point > 0.0

    # Multi-precision compute peaks
    assert dev.fp32_gflops is not None and dev.fp32_gflops == pytest.approx(
        dev.compute_gflops
    )
    assert dev.fp64_gflops is not None and dev.fp64_gflops > 0.0
    assert dev.int8_giops is not None and dev.int8_giops > 0.0

    # Memory hierarchy & working-set sweep
    assert dev.l2_bw_gbs is not None and dev.l2_bw_gbs > 0.0
    assert dev.l1_size_bytes is not None and dev.l1_size_bytes >= 4096
    assert dev.l2_size_bytes is not None and dev.l2_size_bytes > dev.l1_size_bytes
    assert len(dev.cache_sweep) >= 10
    assert dev.cache_sweep[0]["bytes"] == 4096.0
    assert dev.cache_sweep[-1]["bytes"] >= 16_777_216.0
    assert all(pt["bw_gbs"] > 0.0 for pt in dev.cache_sweep)

    # Latency (compiled C pointer-chasing)
    if shutil.which("cc") or shutil.which("gcc") or shutil.which("clang"):
        assert dev.dram_latency_ns is not None
        assert 5.0 < dev.dram_latency_ns < 5000.0
        assert "dram_latency_ns" in dev.probes_measured

    # Hardware topology
    assert dev.compute_units is not None and dev.compute_units >= 1
    assert dev.simd_width_bits is not None and dev.simd_width_bits >= 128
    assert dev.warp_size is not None and dev.warp_size >= 4

    # Probes provenance
    for expected in (
        "dram_bw_gbs",
        "l1_bw_gbs",
        "l2_bw_gbs",
        "cache_sweep",
        "fp32_gflops",
        "fp64_gflops",
        "int8_giops",
        "launch_overhead_us",
        "topology_query",
    ):
        assert expected in dev.probes_measured

    # Roofline card summary contains key sections
    card = dev.summary()
    assert "DRAM/L2 STREAM Bandwidth" in card
    assert "L2 Cache Bandwidth" in card
    assert "L1 Cache Bandwidth" in card
    assert "FP64 Compute Ceiling" in card
    assert "FP32 Compute Ceiling" in card
    assert "INT8 Dot-Product Ceiling" in card
    assert "Probes Measured" in card

    # Cache hit returns identical object; standard suite uses separate cache slot
    dev_cached = calibrate_device(
        "c", suite="full", cache=True, force=False, cache_dir=tmp_path
    )
    assert dev_cached == dev

    dev_std = calibrate_device(
        "c", suite="standard", cache=True, force=True, cache_dir=tmp_path
    )
    assert dev_std.cache_sweep == []
    assert dev_std.dram_bw_gbs > 0.0
    # Full cache must remain intact after running standard
    dev_full_again = calibrate_device(
        "c", suite="full", cache=True, force=False, cache_dir=tmp_path
    )
    assert dev_full_again == dev

    with pytest.raises(ValueError, match="unknown calibration suite"):
        calibrate_device("c", suite="invalid_suite", cache=False)


def test_cpu_numpy_fallback_full_suite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When no C compiler is on PATH, NumPy fallback still populates full metrics."""
    import loopty.profiler as prof_mod

    monkeypatch.setattr(prof_mod.shutil, "which", lambda _name: None)
    dev = calibrate_device("c", suite="full", cache=False, cache_dir=tmp_path)
    assert dev.dram_bw_gbs > 0.0
    assert dev.l1_bw_gbs > 0.0
    assert dev.l2_bw_gbs is not None and dev.l2_bw_gbs > 0.0
    assert dev.fp64_gflops is not None and dev.fp64_gflops > 0.0
    assert dev.fp32_gflops is not None and dev.fp32_gflops > 0.0
    assert dev.int8_giops is not None and dev.int8_giops > 0.0
    assert len(dev.cache_sweep) >= 8
    assert "cache_sweep" in dev.probes_measured


# }}}


# {{{ 2. JSON save/load round-trip & 8-field backwards compatibility


def test_calibrated_device_save_load_roundtrip_and_backcompat(
    tmp_path: Path,
) -> None:
    """save()/load() round-trips extended profiles and loads legacy 8-field JSON."""
    exotic = CalibratedDevice(
        target="opencl",
        fingerprint="abcdef0123456789",
        device_label="opencl-gpu-96cu",
        dram_bw_gbs=760.5,
        l1_bw_gbs=9500.0,
        compute_gflops=40000.0,
        launch_overhead_us=7.25,
        calibrated_at=1700000000.0,
        fp64_gflops=625.0,
        fp32_gflops=40000.0,
        fp16_gflops=80000.0,
        int8_giops=160000.0,
        l2_bw_gbs=2400.0,
        local_mem_bw_gbs=11200.0,
        l1_size_bytes=32768,
        l2_size_bytes=6291456,
        cache_sweep=[
            {"bytes": 16384.0, "bw_gbs": 9500.0},
            {"bytes": 1048576.0, "bw_gbs": 2400.0},
            {"bytes": 67108864.0, "bw_gbs": 760.5},
        ],
        dram_latency_ns=620.0,
        h2d_bw_gbs=24.0,
        d2h_bw_gbs=22.5,
        warp_size=64,
        simd_width_bits=128,
        max_work_group_size=1024,
        local_mem_bytes=65536,
        compute_units=96,
        probes_measured=[
            "dram_bw_gbs",
            "l1_bw_gbs",
            "l2_bw_gbs",
            "local_mem_bw_gbs",
            "fp64_gflops",
            "fp32_gflops",
            "fp16_gflops",
            "int8_giops",
            "dram_latency_ns",
            "h2d_bw_gbs",
            "d2h_bw_gbs",
            "topology_query",
        ],
    )
    out_path = tmp_path / "profiles" / "exotic_gpu.json"
    saved = exotic.save(out_path)
    assert saved == out_path
    raw = out_path.read_text(encoding="utf-8")
    _assert_neutral_json_text(raw, tmp_path, out_path)

    loaded = CalibratedDevice.load(out_path)
    assert loaded == exotic

    # Legacy 8-field JSON (pre-v2 cache format) must load cleanly without error!
    legacy_path = tmp_path / "legacy_v1.json"
    legacy_payload = {
        "target": "c",
        "fingerprint": "0011223344556677",
        "device_label": "host-c-x86_64-8t-avx2,fma",
        "dram_bw_gbs": 42.5,
        "l1_bw_gbs": 260.0,
        "compute_gflops": 310.0,
        "launch_overhead_us": 0.4,
        "calibrated_at": 123456.0,
    }
    legacy_path.write_text(json.dumps(legacy_payload), encoding="utf-8")
    v1 = CalibratedDevice.load(legacy_path)
    assert v1.target == "c"
    assert v1.dram_bw_gbs == pytest.approx(42.5)
    assert v1.l1_bw_gbs == pytest.approx(260.0)
    assert v1.compute_gflops == pytest.approx(310.0)
    assert v1.fp32_gflops == pytest.approx(310.0)
    assert v1.fp64_gflops is None
    assert v1.fp16_gflops is None
    assert v1.int8_giops is None
    assert v1.l2_bw_gbs is None
    assert v1.dram_latency_ns is None
    assert v1.h2d_bw_gbs is None
    assert v1.d2h_bw_gbs is None
    assert v1.cache_sweep == []
    assert v1.probes_measured == []


# }}}


# {{{ 3. to_hardware_profile() preserves exotic measured ceilings without preset clobber


@kernel
def _fp64_gemm(
    A: Arr[Fin[M], Fin[K], np.float64],
    B: Arr[Fin[K], Fin[N], np.float64],
    C: Arr[Fin[M], Fin[N], np.float64],
):
    for i in C.dom:
        for j in C.dom[i]:
            C[i, j] = reduce_sum(A[i, k] * B[k, j] for k in A.dom[i])


def test_to_hardware_profile_preserves_exotic_consumer_gpu_ceilings() -> None:
    """Exotic GPU (1/64 FP64, warp=64, latency=620 ns) is never clobbered by presets."""
    consumer_gpu = CalibratedDevice(
        target="opencl",
        fingerprint="exoticrdna99",
        device_label="opencl-gpu-96cu",
        dram_bw_gbs=760.0,
        l1_bw_gbs=9500.0,
        compute_gflops=40000.0,
        launch_overhead_us=7.5,
        calibrated_at=1000.0,
        fp64_gflops=625.0,  # 1/64 FP64 ratio!
        fp32_gflops=40000.0,
        fp16_gflops=80000.0,  # 2x FP32 (no 15x Hopper Tensor Core!)
        int8_giops=160000.0,
        l2_bw_gbs=2400.0,
        local_mem_bw_gbs=11000.0,
        dram_latency_ns=620.0,
        h2d_bw_gbs=24.0,
        d2h_bw_gbs=22.0,
        warp_size=64,
        simd_width_bits=128,
        max_work_group_size=1024,
        local_mem_bytes=65536,
        compute_units=96,
        probes_measured=["fp64_gflops", "fp32_gflops", "fp16_gflops", "int8_giops"],
    )
    hw = consumer_gpu.to_hardware_profile()
    assert isinstance(hw, HardwareProfile)
    assert hw.name == "opencl-gpu-96cu"
    assert hw.kind == "gpu"
    assert hw.peak_bw_gb_s == pytest.approx(760.0)
    assert hw.l1_bw_gb_s == pytest.approx(9500.0)
    assert hw.dram_latency_ns == pytest.approx(620.0)
    assert hw.launch_latency_us == pytest.approx(7.5)
    assert hw.warp_size == 64
    assert hw.num_sms == 96
    assert hw.local_mem_bytes == 65536
    # Exact 1/64 FP64 ratio preserved (NOT overwritten by Hopper 1/2 ratio = 20000!)
    assert hw.simd_fp32_gflops == pytest.approx(40000.0)
    assert hw.scalar_fp32_gflops == pytest.approx(40000.0)
    assert hw.scalar_fp64_gflops == pytest.approx(625.0)
    assert hw.tensor_fp16_gflops == pytest.approx(80000.0)
    assert hw.supports_tensor_core is False
    assert hw.int8_dot_gops == pytest.approx(160000.0)
    assert hw.dp4a_gops == pytest.approx(160000.0)
    # Little's-Law BDP uses exact measured dram_latency_ns * peak_bw_gb_s
    assert hw.bandwidth_delay_product_bytes == pytest.approx(760.0 * 620.0)

    # Flows directly into analyze_roofline with exact 625 GFLOP/s FP64 ceiling
    sched = Schedule(_fp64_gemm, target="opencl")
    rep = analyze_roofline(sched, profile=hw, shapes={"M": 512, "N": 512, "K": 512})
    assert rep.profile.scalar_fp64_gflops == pytest.approx(625.0)
    assert rep.profile.warp_size == 64
    assert rep.profile.dram_latency_ns == pytest.approx(620.0)


# }}}


# {{{ 4. CLI tests: `loopty calibrate` & `loopty roofline --profile <device.json>`


ROOFLINE_CLI_FIXTURE = '''
from __future__ import annotations
import numpy as np
from loopty import Arr, Fin, kernel, reduce_sum

@kernel
def gemm_f64(
    A: Arr[Fin[M], Fin[K], np.float64],
    B: Arr[Fin[K], Fin[N], np.float64],
    C: Arr[Fin[M], Fin[N], np.float64],
):
    for i in C.dom:
        for j in C.dom[i]:
            C[i, j] = reduce_sum(A[i, k] * B[k, j] for k in A.dom[i])
'''


def test_cli_calibrate_cpu_full_save_json_and_roofline_bridge(
    tmp_path: Path, capsys
) -> None:
    """`loopty calibrate --target c --suite full --save ... --json` + roofline load."""
    save_path = tmp_path / "host_cpu.json"
    code = main(
        [
            "calibrate",
            "--target",
            "c",
            "--suite",
            "full",
            "--save",
            str(save_path),
            "--json",
            "--no-cache",
        ]
    )
    out = capsys.readouterr().out
    assert code == 0, out
    _assert_neutral_json_text(out, tmp_path, save_path)
    payload = json.loads(out)
    assert payload["target"] == "c"
    assert payload["dram_bw_gbs"] > 0.0
    assert payload["fp32_gflops"] > 0.0
    assert payload["fp64_gflops"] > 0.0
    assert payload["int8_giops"] > 0.0
    assert len(payload["cache_sweep"]) >= 8
    assert len(payload["probes_measured"]) >= 5

    # Saved file matches stdout JSON and stays neutral
    saved_raw = save_path.read_text(encoding="utf-8")
    _assert_neutral_json_text(saved_raw, tmp_path, save_path)
    assert json.loads(saved_raw) == payload

    # Human-readable roofline card without --json
    code_card = main(
        ["calibrate", "--target", "c", "--suite", "standard", "--no-cache"]
    )
    card_out = capsys.readouterr().out
    assert code_card == 0, card_out
    assert "Calibrated Device" in card_out
    assert "DRAM/L2 STREAM Bandwidth" in card_out
    assert "FP32 Compute Ceiling" in card_out

    # Feed a saved exotic CalibratedDevice JSON into `loopty roofline --profile`
    exotic_json = tmp_path / "exotic.json"
    CalibratedDevice(
        target="opencl",
        fingerprint="cliroof123",
        device_label="opencl-gpu-48cu",
        dram_bw_gbs=512.0,
        l1_bw_gbs=4096.0,
        compute_gflops=20000.0,
        launch_overhead_us=9.0,
        calibrated_at=1000.0,
        fp64_gflops=312.5,
        fp32_gflops=20000.0,
        dram_latency_ns=580.0,
        warp_size=64,
        compute_units=48,
        probes_measured=["fp64_gflops", "fp32_gflops", "dram_latency_ns"],
    ).save(exotic_json)

    kfile = tmp_path / "k_roof.py"
    kfile.write_text(ROOFLINE_CLI_FIXTURE, encoding="utf-8")
    roof_json = tmp_path / "roof_out.json"
    rc = main(
        [
            "roofline",
            str(kfile),
            "--profile",
            str(exotic_json),
            "--shapes",
            "M=256,N=256,K=256",
            "--json",
            str(roof_json),
        ]
    )
    roof_out = capsys.readouterr().out
    assert rc == 0, roof_out
    assert "opencl-gpu-48cu" in roof_out

    roof_raw = roof_json.read_text(encoding="utf-8")
    _assert_neutral_json_text(roof_raw, tmp_path, exotic_json, kfile, roof_json)
    roof_data = json.loads(roof_raw)
    assert roof_data["profile"] == "opencl-gpu-48cu"
    prof = roof_data["reports"][0]["profile"]
    assert prof["peak_bw_gb_s"] == pytest.approx(512.0)
    assert prof["scalar_fp64_gflops"] == pytest.approx(312.5)
    assert prof["warp_size"] == 64
    assert prof["dram_latency_ns"] == pytest.approx(580.0)

    # Missing JSON profile file exits cleanly with code 1
    rc_missing = main(
        ["roofline", str(kfile), "--profile", str(tmp_path / "does_not_exist.json")]
    )
    assert rc_missing == 1
    assert "not found" in capsys.readouterr().out


def test_cli_calibrate_wasm_and_cuda_json(tmp_path: Path, capsys) -> None:
    """`loopty calibrate --target wasm --json` and `cuda` emit valid neutral JSON."""
    for target in ("wasm", "wasm_relaxed_simd", "cuda"):
        code = main(["calibrate", "--target", target, "--json", "--no-cache"])
        out = capsys.readouterr().out
        assert code == 0, out
        _assert_neutral_json_text(out, tmp_path)
        data = json.loads(out)
        assert data["dram_bw_gbs"] > 0.0
        assert data["l1_bw_gbs"] > 0.0
        assert data["compute_gflops"] > 0.0
        assert data["fp32_gflops"] > 0.0
        assert isinstance(data["probes_measured"], list)
        assert len(data["probes_measured"]) >= 1


# }}}


# {{{ 5. Live OpenCL full calibration (skipped cleanly if pyopencl/device absent)


def test_live_opencl_full_calibration(tmp_path: Path) -> None:
    """Live OpenCL 'full' calibration measures topology, multi-precision, H2D/D2H."""
    cl = pytest.importorskip("pyopencl")
    try:
        devs = [d for p in cl.get_platforms() for d in p.get_devices()]
    except Exception:  # noqa: BLE001
        devs = []
    if not devs:
        pytest.skip("no OpenCL device available")

    dev = calibrate_device(
        "opencl", suite="full", cache=True, force=True, cache_dir=tmp_path
    )
    assert dev.target == "opencl"
    assert dev.dram_bw_gbs > 0.0
    assert dev.l1_bw_gbs > 0.0
    assert dev.compute_gflops > 0.0
    assert dev.fp32_gflops is not None and dev.fp32_gflops > 0.0
    assert dev.int8_giops is not None and dev.int8_giops > 0.0
    assert dev.h2d_bw_gbs is not None and dev.h2d_bw_gbs > 0.0
    assert dev.d2h_bw_gbs is not None and dev.d2h_bw_gbs > 0.0
    assert dev.dram_latency_ns is not None and dev.dram_latency_ns > 0.0
    assert dev.compute_units is not None and dev.compute_units >= 1
    assert dev.max_work_group_size is not None and dev.max_work_group_size >= 1
    assert len(dev.cache_sweep) >= 4
    assert "h2d_bw_gbs" in dev.probes_measured
    assert "d2h_bw_gbs" in dev.probes_measured


# }}}


# {{{ 6. Lazy import hygiene & CLI parser defaults


def test_calibrate_cli_parser_and_lazy_import_hygiene() -> None:
    """Parsing `loopty calibrate` args and importing profiler loads zero heavy deps."""
    parser = build_parser()
    parsed = parser.parse_args(["calibrate"])
    assert parsed.verb == "calibrate"
    assert parsed.target == "c"
    assert parsed.suite == "full"  # CLI default is 'full'
    assert parsed.save is None
    assert parsed.json is False
    assert parsed.force is False
    assert parsed.no_cache is False

    probe = """import sys
import loopty
import loopty.cli
import loopty.profiler
loopty.cli.build_parser().parse_args(
    ["calibrate", "--target", "wasm", "--suite", "full", "--json"]
)
forbidden = (
    "loopy",
    "islpy",
    "pyopencl",
    "wasmtime",
    "torch",
    "loopty.wasm",
    "loopty.tools",
    "loopty.stdlib",
)
loaded = [m for m in forbidden if m in sys.modules]
assert not loaded, loaded
"""
    subprocess.run([sys.executable, "-c", probe], check=True)


# }}}
