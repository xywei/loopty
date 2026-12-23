# ruff: noqa: F821
"""Tests for autotune parity gate, JSON disk cache, and ``loopty roofline`` CLI."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from loopty import Arr, Fin, Schedule, kernel
from loopty.cli import build_parser, main
from loopty.perf.autotune import AutotuneSpace, autotune
from loopty.perf.profiler import CalibratedDevice, calibrate_device


@kernel
def _vec_triad(
    a: Arr[Fin[n], np.float32],
    b: Arr[Fin[n], np.float32],
    s: np.float32,
    c: Arr[Fin[n], np.float32],
):
    for i in c.dom:
        c[i] = a[i] + s * b[i]


@kernel
def _vec_triad_wrong(
    a: Arr[Fin[n], np.float32],
    b: Arr[Fin[n], np.float32],
    s: np.float32,
    c: Arr[Fin[n], np.float32],
):
    # Intentionally wrong formula (drops s * b[i]) so it runs faster but fails parity.
    for i in c.dom:
        c[i] = a[i] + np.float32(0.0) * (s * b[i])


@kernel
def _vec_triad_biased(
    a: Arr[Fin[n], np.float32],
    b: Arr[Fin[n], np.float32],
    s: np.float32,
    c: Arr[Fin[n], np.float32],
):
    # Small deterministic perturbation of +1e-3 for rtol/atol threshold testing.
    for i in c.dom:
        c[i] = a[i] + s * b[i] + np.float32(1e-3)


@kernel
def _int_double(
    x: Arr[Fin[n], np.int32],
    y: Arr[Fin[n], np.int32],
):
    for i in y.dom:
        y[i] = x[i] + x[i]


@kernel
def _int_double_off_by_one(
    x: Arr[Fin[n], np.int32],
    y: Arr[Fin[n], np.int32],
):
    for i in y.dom:
        y[i] = x[i] + x[i] + np.int32(1)


def _make_dev(fp: str = "testdev01") -> CalibratedDevice:
    return CalibratedDevice(
        target="c",
        fingerprint=fp,
        device_label="host-c-test-4t",
        dram_bw_gbs=40.0,
        l1_bw_gbs=200.0,
        compute_gflops=120.0,
        launch_overhead_us=1.0,
        calibrated_at=0.0,
    )


def _triad_inputs(n: int = 256) -> dict[str, object]:
    rng = np.random.default_rng(42)
    return {
        "a": Arr.from_numpy(rng.normal(size=n).astype(np.float32)),
        "b": Arr.from_numpy(rng.normal(size=n).astype(np.float32)),
        "s": np.float32(1.5),
        "c": Arr.zeros((n,), np.float32),
    }


# {{{ 1. Autotune numerical parity gate


def test_autotune_verify_parity_rejects_fast_wrong_candidate() -> None:
    """verify_parity=True rejects wrong fast schedules with status 'rejected_parity'."""
    dev = _make_dev()
    inputs = _triad_inputs(1024)

    def builder(cfg: dict[str, object]) -> Schedule:
        if cfg["variant"] == "fast_wrong":
            # Give the wrong schedule higher static score (simd + host_isa + split)
            return (
                Schedule(_vec_triad_wrong, target="c")
                .split(_vec_triad_wrong.c.i, 16)
                .simd(_vec_triad_wrong.c.i.inner)
                .with_host_isa()
            )
        return Schedule(_vec_triad, target="c").split(_vec_triad.c.i, 8)

    space = AutotuneSpace(variant=("fast_wrong", "valid_slow"))
    res = autotune(
        builder,
        inputs,
        space=space,
        target="c",
        top_k=2,
        device_profile=dev,
        flops=2.0 * 1024,
        warmup=1,
        repeats=3,
        baseline_schedule=Schedule(_vec_triad, target="c"),
        verify_parity=True,
        rtol=1e-5,
        atol=1e-6,
    )

    assert res.best_config == {"variant": "valid_slow"}
    assert res.n_rejected_parity == 1
    assert res.n_rejected >= 1
    assert res.n_benchmarked == 1
    parity_trials = [t for t in res.trials if t.status == "rejected_parity"]
    assert len(parity_trials) == 1
    assert parity_trials[0].config == {"variant": "fast_wrong"}
    assert "failed parity" in parity_trials[0].reason

    # Verify winner produces exact output
    check = {
        "a": inputs["a"].copy(),
        "b": inputs["b"].copy(),
        "s": inputs["s"],
        "c": Arr.zeros((1024,), np.float32),
    }
    res.best_compiled(**check)
    expected = inputs["a"].numpy() + np.float32(1.5) * inputs["b"].numpy()
    np.testing.assert_allclose(check["c"].numpy(), expected, rtol=1e-5, atol=1e-6)


def test_autotune_verify_parity_all_fail_raises() -> None:
    """When every top-K candidate fails parity, autotune raises RuntimeError."""
    dev = _make_dev()
    inputs = _triad_inputs(128)

    def builder(cfg: dict[str, object]) -> Schedule:
        return Schedule(_vec_triad_wrong, target="c").split(
            _vec_triad_wrong.c.i, int(cfg["tile"])
        )

    space = AutotuneSpace(tile=(4, 8))
    with pytest.raises(RuntimeError, match="parity verification"):
        autotune(
            builder,
            inputs,
            space=space,
            target="c",
            top_k=2,
            device_profile=dev,
            warmup=0,
            repeats=2,
            baseline_schedule=Schedule(_vec_triad, target="c"),
            verify_parity=True,
        )


def test_autotune_verify_parity_direct_kernel_and_native_body() -> None:
    """Direct @kernel autotune validates against native Python execution."""
    dev = _make_dev()
    inputs = _triad_inputs(128)
    space = AutotuneSpace(tile_i=(1, 8, 16), simd=(False, True))
    res = autotune(
        _vec_triad,
        inputs,
        space=space,
        target="c",
        top_k=3,
        device_profile=dev,
        warmup=0,
        repeats=2,
        verify_parity=True,
        rtol=1e-5,
        atol=1e-6,
    )
    assert res.n_rejected_parity == 0
    assert res.n_benchmarked >= 1

    # Stand-in kernel whose native Python body disagrees with its traced Term:
    # verify_parity=True must catch the discrepancy against native Python.
    class MismatchedNativeKernel:
        term = _vec_triad.term
        __name__ = "mismatched_native"
        c = _vec_triad.c

        def __call__(self, a, b, s, c):
            c.numpy()[...] = 99.0 * a.numpy()

    with pytest.raises(RuntimeError, match="parity verification"):
        autotune(
            MismatchedNativeKernel(),
            inputs,
            space=AutotuneSpace(tile_i=(4,)),
            target="c",
            top_k=1,
            device_profile=dev,
            warmup=0,
            repeats=1,
            verify_parity=True,
        )


def test_autotune_verify_parity_rtol_atol_and_integer_exact() -> None:
    """Parity gate honors rtol/atol for floats and exact equality for integers."""
    dev = _make_dev()
    inputs = _triad_inputs(128)

    def biased_builder(cfg: dict[str, object]) -> Schedule:
        return Schedule(_vec_triad_biased, target="c").split(
            _vec_triad_biased.c.i, int(cfg["tile"])
        )

    space = AutotuneSpace(tile=(4,))
    # Strict tolerance rejects the 1e-3 bias
    with pytest.raises(RuntimeError, match="parity verification"):
        autotune(
            biased_builder,
            inputs,
            space=space,
            target="c",
            top_k=1,
            device_profile=dev,
            warmup=0,
            repeats=1,
            baseline_schedule=Schedule(_vec_triad, target="c"),
            verify_parity=True,
            rtol=1e-5,
            atol=1e-5,
        )

    # Relaxed tolerance accepts the 1e-3 bias
    ok_res = autotune(
        biased_builder,
        inputs,
        space=space,
        target="c",
        top_k=1,
        device_profile=dev,
        warmup=0,
        repeats=1,
        baseline_schedule=Schedule(_vec_triad, target="c"),
        verify_parity=True,
        rtol=1e-2,
        atol=1e-2,
    )
    assert ok_res.n_rejected_parity == 0
    assert ok_res.best_config == {"tile": 4}

    # Integer outputs require exact equality (off-by-1 fails even on large ints)
    int_inputs = {
        "x": Arr.from_numpy(np.full(64, 100_000, dtype=np.int32)),
        "y": Arr.zeros((64,), np.int32),
    }

    def int_builder(cfg: dict[str, object]) -> Schedule:
        if cfg["bad"]:
            return (
                Schedule(_int_double_off_by_one, target="c")
                .split(_int_double_off_by_one.y.i, 8)
                .simd(_int_double_off_by_one.y.i.inner)
                .with_host_isa()
            )
        return Schedule(_int_double, target="c").split(_int_double.y.i, 8)

    int_res = autotune(
        int_builder,
        int_inputs,
        space=AutotuneSpace(bad=(True, False)),
        target="c",
        top_k=2,
        device_profile=dev,
        warmup=0,
        repeats=1,
        baseline_schedule=Schedule(_int_double, target="c"),
        verify_parity=True,
        rtol=1e-2,
        atol=1e-2,
    )
    assert int_res.best_config == {"bad": False}
    assert int_res.n_rejected_parity == 1


# }}}


# {{{ 2. Persistent neutral JSON disk cache


def test_autotune_disk_cache_persists_reloads_and_stays_neutral(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """cache_dir persists neutral JSON and reloads without re-benchmarking."""
    import importlib

    at_mod = importlib.import_module("loopty.perf.autotune")

    cache_dir = tmp_path / "autotune_cache"
    dev = calibrate_device("c", cache=True, cache_dir=tmp_path / "profiles")
    inputs = _triad_inputs(256)
    space = AutotuneSpace(tile=(4, 8, 16), simd=(False, True))

    build_calls = 0

    def builder(cfg: dict[str, object]) -> Schedule:
        nonlocal build_calls
        build_calls += 1
        s = Schedule(_vec_triad, target="c").split(_vec_triad.c.i, int(cfg["tile"]))
        if cfg["simd"]:
            s = s.simd(_vec_triad.c.i.inner)
        return s.with_host_isa()

    res1 = autotune(
        builder,
        inputs,
        space=space,
        target="c",
        top_k=2,
        device_profile=dev,
        warmup=0,
        repeats=2,
        baseline_schedule=Schedule(_vec_triad, target="c"),
        verify_parity=True,
        cache_dir=cache_dir,
    )
    assert res1.cache_hit is False
    assert build_calls == len(space)

    json_files = list(cache_dir.glob("autotune_*.json"))
    assert len(json_files) == 1
    raw_text = json_files[0].read_text(encoding="utf-8")
    data = json.loads(raw_text)

    # Required neutral cache keys & metadata
    assert data["format_version"] == 1
    assert (
        isinstance(data["kernel_fingerprint"], str)
        and len(data["kernel_fingerprint"]) == 24
    )
    assert isinstance(data["space_hash"], str) and len(data["space_hash"]) == 24
    assert data["target"] == "c"
    assert data["device_fingerprint"] == dev.fingerprint
    assert data["best_config"] == res1.best_config
    assert data["verified_parity"] is True

    # Privacy hygiene: zero private hostnames or local paths in cached JSON
    home = os.path.expanduser("~")
    if len(home) > 1:
        assert home not in raw_text
    assert str(tmp_path) not in raw_text
    host = socket.gethostname()
    if len(host) >= 3:
        assert host not in raw_text

    # Second call must hit cache: 0 profile_kernel calls and only 1 builder call
    profile_calls = 0
    orig_profile = at_mod.profile_kernel

    def counting_profile(*a, **kw):
        nonlocal profile_calls
        profile_calls += 1
        return orig_profile(*a, **kw)

    monkeypatch.setattr(at_mod, "profile_kernel", counting_profile)
    build_calls = 0

    res2 = autotune(
        builder,
        inputs,
        space=space,
        target="c",
        top_k=2,
        device_profile=dev,
        warmup=0,
        repeats=2,
        baseline_schedule=Schedule(_vec_triad, target="c"),
        verify_parity=True,
        cache_dir=cache_dir,
    )
    assert res2.cache_hit is True
    assert res2.best_config == res1.best_config
    assert res2.best_ms == pytest.approx(res1.best_ms)
    assert profile_calls == 0
    assert build_calls == 1
    assert "Cache: **hit**" in res2.summary()

    # Reloaded best_compiled is immediately executable and accurate
    check = {
        "a": inputs["a"].copy(),
        "b": inputs["b"].copy(),
        "s": inputs["s"],
        "c": Arr.zeros((256,), np.float32),
    }
    res2.best_compiled(**check)
    expected = inputs["a"].numpy() + np.float32(1.5) * inputs["b"].numpy()
    np.testing.assert_allclose(check["c"].numpy(), expected, rtol=1e-5, atol=1e-6)


def test_autotune_disk_cache_key_isolation_and_parity_upgrade(tmp_path: Path) -> None:
    """Changing space, device_fingerprint, or enabling verify_parity misses cache."""
    cache_dir = tmp_path / "cache"
    dev_a = _make_dev("device_a_fp")
    dev_b = _make_dev("device_b_fp")
    inputs = _triad_inputs(128)
    space1 = AutotuneSpace(tile_i=(4, 8))
    space2 = AutotuneSpace(tile_i=(4, 16))

    # Populate cache without parity verification
    r1 = autotune(
        _vec_triad,
        inputs,
        space=space1,
        target="c",
        top_k=2,
        device_profile=dev_a,
        warmup=0,
        repeats=1,
        verify_parity=False,
        cache_dir=cache_dir,
    )
    assert r1.cache_hit is False

    # Same key without parity -> hit
    r1_hit = autotune(
        _vec_triad,
        inputs,
        space=space1,
        target="c",
        top_k=2,
        device_profile=dev_a,
        warmup=0,
        repeats=1,
        verify_parity=False,
        cache_dir=cache_dir,
    )
    assert r1_hit.cache_hit is True

    # Requesting verify_parity=True on an unverified cache entry -> miss + upgrade
    r1_ver = autotune(
        _vec_triad,
        inputs,
        space=space1,
        target="c",
        top_k=2,
        device_profile=dev_a,
        warmup=0,
        repeats=1,
        verify_parity=True,
        cache_dir=cache_dir,
    )
    assert r1_ver.cache_hit is False

    # Now verify_parity=True hits the upgraded entry
    r1_ver_hit = autotune(
        _vec_triad,
        inputs,
        space=space1,
        target="c",
        top_k=2,
        device_profile=dev_a,
        warmup=0,
        repeats=1,
        verify_parity=True,
        cache_dir=cache_dir,
    )
    assert r1_ver_hit.cache_hit is True

    # Different space -> miss
    r_space2 = autotune(
        _vec_triad,
        inputs,
        space=space2,
        target="c",
        top_k=2,
        device_profile=dev_a,
        warmup=0,
        repeats=1,
        verify_parity=True,
        cache_dir=cache_dir,
    )
    assert r_space2.cache_hit is False

    # Different device fingerprint -> miss
    r_dev_b = autotune(
        _vec_triad,
        inputs,
        space=space1,
        target="c",
        top_k=2,
        device_profile=dev_b,
        warmup=0,
        repeats=1,
        verify_parity=True,
        cache_dir=cache_dir,
    )
    assert r_dev_b.cache_hit is False

    # Corrupt cache file recovers cleanly as a miss
    for jf in cache_dir.glob("autotune_*.json"):
        jf.write_text("{corrupt json", encoding="utf-8")
    r_recover = autotune(
        _vec_triad,
        inputs,
        space=space1,
        target="c",
        top_k=2,
        device_profile=dev_a,
        warmup=0,
        repeats=1,
        verify_parity=True,
        cache_dir=cache_dir,
    )
    assert r_recover.cache_hit is False


# }}}


# {{{ 3. `loopty roofline` CLI verb


ROOFLINE_FIXTURE = '''
"""Offline roofline CLI fixture with two kernels and one schedule."""

from __future__ import annotations

import numpy as np

from loopty import Arr, DType, Fin, Schedule, kernel, reduce_sum

F32 = DType("F32", default=np.float32)


@kernel
def gemm(
    A: Arr[Fin[M], Fin[K], np.float32],
    B: Arr[Fin[K], Fin[N], np.float32],
    C: Arr[Fin[M], Fin[N], np.float32],
):
    for i in C.dom:
        for j in C.dom[i]:
            C[i, j] = reduce_sum(A[i, k] * B[k, j] for k in A.dom[i])


@kernel
def axpy(
    x: Arr[Fin[N], F32],
    y: Arr[Fin[N], F32],
):
    for i in y.dom:
        y[i] = 2.0 * x[i] + y[i]


axpy_tiled = Schedule(axpy, target="c").split(axpy.i, 8)
'''


def test_cli_roofline_markdown_and_suggest(tmp_path: Path, capsys) -> None:
    """loopty roofline prints offline 3-layer Markdown reports and suggestions."""
    path = tmp_path / "kernels_roofline.py"
    path.write_text(ROOFLINE_FIXTURE, encoding="utf-8")

    code = main(
        [
            "roofline",
            str(path),
            "--profile",
            "hopper_gpu",
            "--shapes",
            "M=512,N=512,K=512",
            "--suggest",
        ]
    )
    out = capsys.readouterr().out
    assert code == 0, out
    assert "### RooflineReport: `gemm` on `hopper_gpu`" in out
    assert "### RooflineReport: `axpy" in out
    assert "K=512, M=512, N=512" in out
    assert "Little's-Law Latency & Memory-Transaction Analysis" in out
    assert "#### Optimization Opportunities" in out
    assert "contraction_pipe" in out or "reuse_tiling" in out


def test_cli_roofline_kernel_filter_and_json_output(tmp_path: Path, capsys) -> None:
    """--kernel selects one kernel/schedule and --json writes neutral JSON."""
    path = tmp_path / "kernels_roofline_json.py"
    path.write_text(ROOFLINE_FIXTURE, encoding="utf-8")
    out_json = tmp_path / "out" / "roofline.json"

    code = main(
        [
            "roofline",
            str(path),
            "--kernel",
            "gemm",
            "--profile",
            "cpu",
            "--shapes",
            "M=256,N=256,K=256",
            "--suggest",
            "--json",
            str(out_json),
        ]
    )
    out = capsys.readouterr().out
    assert code == 0, out
    assert "`gemm`" in out
    assert "`axpy`" not in out

    raw = out_json.read_text(encoding="utf-8")
    assert str(tmp_path) not in raw
    payload = json.loads(raw)
    assert payload["profile"] == "cpu"
    assert payload["shapes"] == {"M": 256, "N": 256, "K": 256}
    assert len(payload["reports"]) == 1
    rep = payload["reports"][0]
    assert rep["kernel_name"] == "gemm"
    assert rep["profile"]["name"] == "cpu"
    assert rep["resolved_shapes"] == {"M": 256, "N": 256, "K": 256}
    assert rep["arithmetic_intensity"] > 0.0
    assert 0.0 <= rep["roofline_fraction"] <= 1.0
    assert isinstance(rep["bottleneck"], str) and rep["bottleneck"]
    assert isinstance(rep["suggestions"], list) and len(rep["suggestions"]) >= 1

    # Also verify selecting a generic schedule by module variable name
    code2 = main(
        ["roofline", str(path), "--kernel", "axpy_tiled", "--shapes", "N=1024"]
    )
    out2 = capsys.readouterr().out
    assert code2 == 0, out2
    assert "axpy" in out2
    assert "N=1024" in out2


def test_cli_roofline_error_cases(tmp_path: Path, capsys) -> None:
    """Missing files, bad shapes, unknown profiles, and unknown kernels exit 1."""
    # Missing file
    assert main(["roofline", str(tmp_path / "missing.py")]) == 1
    assert "file not found" in capsys.readouterr().out

    path = tmp_path / "fixture_err.py"
    path.write_text(ROOFLINE_FIXTURE, encoding="utf-8")

    # Malformed --shapes
    assert main(["roofline", str(path), "--shapes", "M=abc"]) == 1
    assert "invalid integer" in capsys.readouterr().out
    assert main(["roofline", str(path), "--shapes", "M128"]) == 1
    assert "expected K=V" in capsys.readouterr().out
    assert main(["roofline", str(path), "--shapes", "M=0"]) == 1
    assert "must be positive" in capsys.readouterr().out

    # Unknown --profile
    assert main(["roofline", str(path), "--profile", "nonexistent_hw"]) == 1
    assert "unknown hardware profile" in capsys.readouterr().out

    # Unknown --kernel
    assert main(["roofline", str(path), "--kernel", "no_such_kernel"]) == 1
    assert "not found" in capsys.readouterr().out

    # Empty file with no kernels
    empty = tmp_path / "empty_roofline.py"
    empty.write_text("x = 42\n", encoding="utf-8")
    assert main(["roofline", str(empty)]) == 1
    assert "no Loopty kernels or schedules found" in capsys.readouterr().out


# }}}


# {{{ 4. Lazy import hygiene


def test_cli_roofline_and_autotune_lazy_import_hygiene() -> None:
    """Importing autotune and cli + parsing roofline args imports zero heavy deps."""
    parser = build_parser()
    parsed = parser.parse_args(
        [
            "roofline",
            "dummy.py",
            "--kernel",
            "k",
            "--profile",
            "hopper_gpu",
            "--shapes",
            "M=64,N=64",
            "--suggest",
            "--json",
            "out.json",
        ]
    )
    assert parsed.verb == "roofline"
    assert parsed.kernel == "k"
    assert parsed.profile == "hopper_gpu"
    assert parsed.shapes == "M=64,N=64"
    assert parsed.suggest is True
    assert parsed.json_out == "out.json"

    probe = """import sys
import loopty
import loopty.perf.autotune
import loopty.cli
loopty.cli.build_parser().parse_args(
    ["roofline", "f.py", "--profile", "cpu", "--shapes", "M=64", "--suggest"]
)
bad = [m for m in ("loopy", "islpy", "pyopencl") if m in sys.modules]
assert not bad, bad
"""
    subprocess.run([sys.executable, "-c", probe], check=True)


# }}}
