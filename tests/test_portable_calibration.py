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

from loopty import Arr, Fin, Schedule, kernel, reduce_sum
from loopty.cli import build_parser, main
from loopty.perf.profiler import CalibratedDevice, calibrate_device
from loopty.perf.roofline import HardwareProfile, analyze_roofline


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
    assert dev.dram_probe_mib is not None and dev.dram_probe_mib >= 12.0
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
    import loopty.perf.profiler as prof_mod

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
        detected_l3_mib=256.0,
        dram_probe_mib=1024.0,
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
    assert v1.detected_l3_mib is None
    assert v1.dram_probe_mib is None
    assert v1.cache_sweep == []
    assert v1.probes_measured == []


def test_l3_detection_and_dram_probe_sizing(tmp_path: Path) -> None:
    """LLC detection deduplicates unique L3 instances and sizes DRAM probe >= 4x L3."""
    from loopty.perf.profiler import (
        _apply_cache_sweep,
        _compute_dram_probe_bytes,
        _detect_available_ram_bytes,
        _detect_host_l3_bytes,
        _parse_cache_size_bytes,
    )

    assert _parse_cache_size_bytes("32768K") == 32 << 20
    assert _parse_cache_size_bytes("256M") == 256 << 20
    assert _parse_cache_size_bytes("1G") == 1 << 30
    assert _parse_cache_size_bytes("8192KiB") == 8 << 20
    assert _parse_cache_size_bytes("0") is None
    assert _parse_cache_size_bytes("invalid") is None

    # Synthetic dual-CCD sysfs topology: 4 CPUs sharing 2 unique 32 MiB Unified L3s
    # plus L1/L2 and an Instruction cache entry that must be ignored.
    sysfs = tmp_path / "sys_cpu"
    for cpu, shared in ((0, "0-1"), (1, "0-1"), (2, "2-3"), (3, "2-3")):
        idx_l2 = sysfs / f"cpu{cpu}" / "cache" / "index2"
        idx_l2.mkdir(parents=True)
        (idx_l2 / "level").write_text("2\n", encoding="utf-8")
        (idx_l2 / "type").write_text("Unified\n", encoding="utf-8")
        (idx_l2 / "size").write_text("1024K\n", encoding="utf-8")
        (idx_l2 / "shared_cpu_list").write_text(f"{cpu}\n", encoding="utf-8")

        idx_l3 = sysfs / f"cpu{cpu}" / "cache" / "index3"
        idx_l3.mkdir(parents=True)
        (idx_l3 / "level").write_text("3\n", encoding="utf-8")
        (idx_l3 / "type").write_text("Unified\n", encoding="utf-8")
        (idx_l3 / "size").write_text("32768K\n", encoding="utf-8")
        (idx_l3 / "shared_cpu_list").write_text(f"{shared}\n", encoding="utf-8")

        idx_l3i = sysfs / f"cpu{cpu}" / "cache" / "index4"
        idx_l3i.mkdir(parents=True)
        (idx_l3i / "level").write_text("3\n", encoding="utf-8")
        (idx_l3i / "type").write_text("Instruction\n", encoding="utf-8")
        (idx_l3i / "size").write_text("16384K\n", encoding="utf-8")
        (idx_l3i / "shared_cpu_list").write_text(f"{shared}\n", encoding="utf-8")

    assert _detect_host_l3_bytes(sysfs_cpu_root=sysfs) == 64 << 20
    assert _detect_host_l3_bytes(sysfs_cpu_root=tmp_path / "missing") is None

    meminfo = tmp_path / "meminfo"
    meminfo.write_text(
        "MemTotal:       395313152 kB\n"
        "MemFree:        120000000 kB\n"
        "MemAvailable:   300000000 kB\n",
        encoding="utf-8",
    )
    assert _detect_available_ram_bytes(meminfo_path=meminfo) == 300_000_000 * 1024

    # 256 MiB total L3 with 256 GiB free RAM -> 1024 MiB (4x L3)
    assert _compute_dram_probe_bytes(256 << 20, 256 << 30) == 1024 << 20
    # 768 MiB total L3 with 512 GiB free RAM -> 3072 MiB (4x L3)
    assert _compute_dram_probe_bytes(768 << 20, 512 << 30) == 3072 << 20
    # 8 MiB desktop L3 with 16 GiB free RAM -> 256 MiB floor
    assert _compute_dram_probe_bytes(8 << 20, 16 << 30) == 256 << 20
    # Unknown L3 -> 256 MiB safe default
    assert _compute_dram_probe_bytes(None, 16 << 30) == 256 << 20
    # RAM-capped: 768 MiB L3 on 4 GiB free RAM -> capped at 25% = 1024 MiB
    assert _compute_dram_probe_bytes(768 << 20, 4 << 30) == 1024 << 20
    # Tiny container: 256 MiB free RAM -> capped at 64 MiB
    assert _compute_dram_probe_bytes(256 << 20, 256 << 20) == 64 << 20

    # A smaller-working-set cache sweep (64 MiB) must not inflate true DRAM BW
    # measured with a 1024 MiB L3-bypassing probe.
    sweep = [
        {"bytes": 16384.0, "bw_gbs": 240.0},
        {"bytes": 524288.0, "bw_gbs": 160.0},
        {"bytes": 67108864.0, "bw_gbs": 980.0},
    ]
    probes: list[str] = []
    _l1, _l2, dram, _l1_sz, _l2_sz = _apply_cache_sweep(
        sweep, 240.0, 420.0, probes, dram_probe_bytes=1024 << 20
    )
    assert dram == pytest.approx(420.0)
    # Summary card renders DRAM probe / detected L3 audit row cleanly
    card = CalibratedDevice(
        target="c",
        fingerprint="abcd0123456789ef",
        device_label="host-c-x86_64-64t-avx512f",
        dram_bw_gbs=420.0,
        l1_bw_gbs=5000.0,
        compute_gflops=11000.0,
        launch_overhead_us=0.1,
        calibrated_at=1000.0,
        detected_l3_mib=256.0,
        dram_probe_mib=1024.0,
    ).summary()
    assert "DRAM Probe / Detected L3" in card
    assert "1024.0 MiB / 256.0 MiB (4.0x L3)" in card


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
import loopty.perf.profiler
loopty.cli.build_parser().parse_args(
    ["calibrate", "--target", "wasm", "--suite", "full", "--json"]
)
forbidden = (
    "loopy",
    "islpy",
    "pyopencl",
    "wasmtime",
    "torch",
    "loopty.backends.wasm",
    "loopty.perf.tools",
    "loopty.stdlib",
)
loaded = [m for m in forbidden if m in sys.modules]
assert not loaded, loaded
"""
    subprocess.run([sys.executable, "-c", probe], check=True)


# }}}
