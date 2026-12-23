"""Tests for Loopty's content-addressed persistent on-disk cache.

Covers all three cache tiers (native shared libraries, emitted target code,
and pure-math ISL oracle verdicts), invalidation invariants, concurrent
multi-process atomic writes, bounded LRU eviction, zero-soundness-regression
for refuted obligations, CLI/public inspection helpers, and real cross-process
cold-vs-warm speedups on ``ml.linear``, ``ml.multi_head_attention``, GEMM,
and SpMV.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

import loopty
from loopty.backends import build_cache
from loopty.backends import disk_cache as _disk_cache
from loopty.cli import main as cli_main

pytest.importorskip("loopy")
isl = pytest.importorskip("islpy")

posix_owners = pytest.mark.skipif(
    not hasattr(os, "getuid"), reason="files have no POSIX owner here"
)


@pytest.fixture
def isolated_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Give each test its own private persistent disk cache directory."""
    root = tmp_path / "loopty_cache"
    monkeypatch.setenv("LOOPTY_CACHE_DIR", str(root))
    monkeypatch.delenv("LOOPTY_NO_DISK_CACHE", raising=False)
    monkeypatch.delenv("LOOPTY_BUILD_CACHE", raising=False)
    monkeypatch.delenv("LOOPTY_CACHE_MAX_MB", raising=False)
    _disk_cache.clear_disk_cache()
    _disk_cache.reset_disk_cache_session_stats()
    return root


def _clean_env(cache_dir: Path, **extra: str) -> dict[str, str]:
    env = dict(os.environ)
    env.pop("LOOPTY_BUILD_CACHE", None)
    env.pop("LOOPTY_NO_DISK_CACHE", None)
    env.pop("LOOPTY_CACHE_MAX_MB", None)
    env["LOOPTY_CACHE_DIR"] = str(cache_dir)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.update(extra)
    return env


def _run_py(code: str, env: dict[str, str]) -> dict:
    proc = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        env=env,
        timeout=180,
    )
    assert proc.returncode == 0, (
        f"subprocess failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    return json.loads(proc.stdout.strip().splitlines()[-1])


# ---------------------------------------------------------------------------
# Configuration, lazy boundary, public & CLI inspection helpers
# ---------------------------------------------------------------------------


def test_lazy_import_boundary_preserved(tmp_path: Path) -> None:
    """Accessing disk_cache_stats/clear_disk_cache imports no heavy backends."""
    probe = """
    import json, sys
    import loopty
    stats = loopty.disk_cache_stats()
    loaded = [m for m in ("loopy", "islpy", "numpy", "pyopencl") if m in sys.modules]
    print(json.dumps({"enabled": stats["enabled"], "loaded": loaded}))
    """
    out = _run_py(probe, _clean_env(tmp_path / "lazy_cache"))
    assert out["enabled"] is True
    assert out["loaded"] == []


def test_env_configuration_and_disable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("LOOPTY_CACHE_DIR", raising=False)
    monkeypatch.delenv("LOOPTY_NO_DISK_CACHE", raising=False)
    monkeypatch.delenv("LOOPTY_BUILD_CACHE", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert _disk_cache.cache_root() == tmp_path / "xdg" / "loopty"
    assert build_cache.location() == tmp_path / "xdg" / "loopty" / "builds"

    monkeypatch.setenv("LOOPTY_CACHE_DIR", str(tmp_path / "custom"))
    assert _disk_cache.cache_root() == tmp_path / "custom"
    assert build_cache.location() == tmp_path / "custom" / "builds"

    monkeypatch.setenv("LOOPTY_NO_DISK_CACHE", "1")
    assert _disk_cache.is_disabled() is True
    assert _disk_cache.cache_root() is None
    assert build_cache.location() is None
    stats = loopty.disk_cache_stats()
    assert stats["enabled"] is False
    assert stats["root"] is None


def test_cli_cache_stats_and_clear(isolated_cache: Path, capsys) -> None:
    assert _disk_cache.put_emitted_code("a" * 48, "void f(void) {}", target="c")
    assert _disk_cache.put_isl_verdict("b" * 48, ok=True, detail="subset")

    assert cli_main(["cache", "stats", "--json"]) == 0
    stats = json.loads(capsys.readouterr().out)
    assert stats["enabled"] is True
    assert stats["tiers"]["emitted_code"]["entries"] == 1
    assert stats["tiers"]["isl_verdicts"]["entries"] == 1

    # Human-readable output
    assert cli_main(["cache", "stats"]) == 0
    human = capsys.readouterr().out
    assert "Loopty persistent disk cache: enabled" in human
    assert "emitted_code" in human

    # Selective tier clear
    assert cli_main(["cache", "clear", "--tier", "isl_verdicts", "--json"]) == 0
    cleared = json.loads(capsys.readouterr().out)
    assert cleared["by_tier"]["isl_verdicts"] == 1
    assert loopty.disk_cache_stats()["tiers"]["emitted_code"]["entries"] == 1
    assert loopty.disk_cache_stats()["tiers"]["isl_verdicts"]["entries"] == 0

    # Full clear
    assert cli_main(["cache", "clear"]) == 0
    msg = capsys.readouterr().out
    assert "cleared 1 file(s)" in msg
    assert loopty.disk_cache_stats()["total_entries"] == 0


# ---------------------------------------------------------------------------
# Tier 1 + Tier 2 invalidation & safety
# ---------------------------------------------------------------------------


def test_invalidation_on_body_schedule_flags_and_disable(tmp_path: Path) -> None:
    """Changing kernel body, schedule, compiler flags, or disabling bypasses cache."""
    cache_dir = tmp_path / "inv_cache"

    def run_variant(
        *,
        scale: str = "2.0",
        tile: int = 4,
        fast_math: bool = False,
        disable: bool = False,
    ) -> dict:
        script = f"""
        from __future__ import annotations
        import json, numpy as np
        from loopty import Arr, Fin, Real, Schedule, disk_cache_stats, emit_code, kernel
        from loopty.schedule.guards import DispatchSchedule

        @kernel
        def axpy(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
            for i in y.dom:
                y[i] = {scale} * x[i] + 1.0

        s = Schedule(axpy).split(axpy.i, {tile})
        code = emit_code(s)
        comp = s.compiled()
        x = np.arange(16, dtype=np.float64)
        y = np.zeros(16, dtype=np.float64)
        comp(x=x, y=y)

        disp = DispatchSchedule(branches=(), fallback=s)
        nc = disp.compile_c(fast_math={fast_math!r})
        y2 = np.zeros(16, dtype=np.float64)
        nc(x=x, y=y2)

        stats = disk_cache_stats()
        print(json.dumps({{
            "y": y.tolist(),
            "y2": y2.tolist(),
            "code": code,
            "flags": list(nc.compile_flags),
            "session": stats["session"],
            "tiers": stats["tiers"],
        }}))
        """
        extra = {"LOOPTY_NO_DISK_CACHE": "1"} if disable else {}
        return _run_py(script, _clean_env(cache_dir, **extra))

    # 1. Cold run populates all tiers.
    cold = run_variant(scale="2.0", tile=4, fast_math=False)
    expected_2 = [2.0 * i + 1.0 for i in range(16)]
    assert cold["y"] == expected_2
    assert cold["y2"] == expected_2
    assert cold["session"]["native_libs"]["writes"] >= 2
    assert cold["session"]["emitted_code"]["writes"] >= 1

    # 2. Identical warm run hits Tier 1 + Tier 2 with zero writes.
    warm = run_variant(scale="2.0", tile=4, fast_math=False)
    assert warm["y"] == expected_2
    assert warm["y2"] == expected_2
    assert warm["code"] == cold["code"]
    assert warm["session"]["native_libs"]["hits"] >= 2
    assert warm["session"]["native_libs"]["writes"] == 0
    assert warm["session"]["emitted_code"]["hits"] >= 1
    assert warm["session"]["emitted_code"]["writes"] == 0

    # 3. Kernel body change invalidates emitted code + native lib!
    body_changed = run_variant(scale="5.0", tile=4, fast_math=False)
    expected_5 = [5.0 * i + 1.0 for i in range(16)]
    assert body_changed["y"] == expected_5
    assert body_changed["y2"] == expected_5
    assert body_changed["code"] != cold["code"]
    assert body_changed["session"]["native_libs"]["writes"] >= 2
    assert body_changed["session"]["emitted_code"]["writes"] >= 1

    # 4. Schedule change invalidates emitted code + native lib!
    sched_changed = run_variant(scale="2.0", tile=8, fast_math=False)
    assert sched_changed["y"] == expected_2
    assert sched_changed["code"] != cold["code"]
    assert sched_changed["session"]["emitted_code"]["writes"] >= 1
    assert sched_changed["session"]["native_libs"]["writes"] >= 2

    # 5. Compiler flag change (fast_math=True) invalidates native lib for compile_c!
    flags_changed = run_variant(scale="2.0", tile=4, fast_math=True)
    assert flags_changed["y2"] == expected_2
    assert flags_changed["flags"] != cold["flags"]
    assert flags_changed["session"]["native_libs"]["writes"] >= 1

    # 6. LOOPTY_NO_DISK_CACHE=1 disables all reads & writes cleanly.
    disabled = run_variant(scale="2.0", tile=4, fast_math=False, disable=True)
    assert disabled["y"] == expected_2
    assert disabled["session"]["native_libs"]["hits"] == 0
    assert disabled["session"]["native_libs"]["writes"] == 0
    assert disabled["session"]["emitted_code"]["hits"] == 0
    assert disabled["session"]["emitted_code"]["writes"] == 0


def test_corrupt_cached_shared_library_recovers_cleanly(
    tmp_path: Path,
) -> None:
    cache_dir = tmp_path / "corrupt_cache"
    env = _clean_env(cache_dir)
    script = """
    from __future__ import annotations
    import json, numpy as np
    from loopty import Arr, Fin, Real, Schedule, kernel

    @kernel
    def scale_k(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
        for i in y.dom:
            y[i] = 3.0 * x[i]

    c = Schedule(scale_k).compiled()
    x = np.array([1.0, 2.0, 3.0, 4.0])
    y = np.zeros(4)
    c(x=x, y=y)
    print(json.dumps({"y": y.tolist()}))
    """
    r1 = _run_py(script, env)
    assert r1["y"] == [3.0, 6.0, 9.0, 12.0]

    # Corrupt every cached .so on disk; a fresh process must gracefully rebuild.
    so_files = list((cache_dir / "native_libs").glob("*.so"))
    assert so_files
    for so in so_files:
        so.write_bytes(b"not-an-elf-binary")

    r2 = _run_py(script, env)
    assert r2["y"] == [3.0, 6.0, 9.0, 12.0]


@posix_owners
def test_world_writable_disk_cache_is_refused(
    isolated_cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_disk_cache, "_WARNED_DIRS", set())
    isolated_cache.mkdir(parents=True, exist_ok=True, mode=0o700)
    isolated_cache.chmod(0o777)
    try:
        with pytest.warns(_disk_cache.UnsafeDiskCache, match="may be written by other"):
            assert _disk_cache.put_emitted_code("c" * 48, "void g(void) {}") is False
        assert _disk_cache.get_emitted_code("c" * 48) is None
    finally:
        isolated_cache.chmod(0o700)


# ---------------------------------------------------------------------------
# Tier 3 — ISL Oracle Verdict Cache & Zero Soundness Regression
# ---------------------------------------------------------------------------


def test_isl_verdict_disk_cache_preserves_proved_and_refuted_soundness(
    tmp_path: Path,
) -> None:
    """Discharged AND refuted Tier 4 ISL obligations round-trip identically."""
    cache_dir = tmp_path / "isl_cache"
    probe = """
    import json
    import islpy as isl
    from lanky.ledger import Fact, Status
    from loopty import IslOracle, disk_cache_stats
    from loopty.verify.oracle import (
        Empty,
        Monotone,
        Subset,
        decide,
        is_bijection_on,
        is_bijective,
        is_empty,
        is_monotone,
        is_subset,
        reset_oracle_fastpath_stats,
    )

    reset_oracle_fastpath_stats(clear_cache=True)

    # Coupled skew sets that bypass Tier 0-3 and exercise Tier 4 ISL.
    skew_a = isl.Set("[n] -> { [i, j] : 0 <= i < n and 0 <= j < n and i + j < n }")
    skew_b = isl.Set("[n] -> { [i, j] : 0 <= i < n and 0 <= j < n and i + j < n + 2 }")
    skew_bad = isl.Set(
        "[n] -> { [i, j] : 0 <= i < n and 0 <= j < n and i + j < n - 1 }"
    )

    v_sub_ok = is_subset(skew_a, skew_b)
    v_sub_ref = is_subset(skew_a, skew_bad)

    # Non-injective map (refuted) and bijective skew map (proved).
    bij_ok_map = isl.Map("[n] -> { [i, j] -> [i + j, j] : 0 <= i < n and 0 <= j < n }")
    bij_bad_map = isl.Map("[n] -> { [i, j] -> [i + j] : 0 <= i < n and 0 <= j < n }")
    v_bij_ok = is_bijective(bij_ok_map)
    v_bij_ref = is_bijective(bij_bad_map)
    v_bij_on_ref = is_bijection_on(
        bij_ok_map,
        isl.Set("[n] -> { [i, j] : 0 <= i <= n and 0 <= j < n }"),
    )

    # Monotone dependence check (valid vs violated) with coupled constraints.
    deps = isl.Map(
        "[n] -> { [i, j] -> [i + 1, j - 1] : "
        "0 <= i < n - 1 and 1 <= j < n and i + j < n }"
    )
    good_sched = isl.Map(
        "[n] -> { [i, j] -> [i + j, i] : 0 <= i < n and 0 <= j < n }"
    )
    bad_sched = isl.Map(
        "[n] -> { [i, j] -> [j, i] : 0 <= i < n and 0 <= j < n }"
    )
    v_mono_ok = is_monotone(good_sched, deps)
    v_mono_ref = is_monotone(bad_sched, deps)

    # Non-empty set checked through IslOracle.establish -> Status.REFUTED!
    nonempty = isl.Set("[n] -> { [i, j] : 0 <= i < n and 0 <= j < n and i + 2*j = 3 }")
    empty_coupled = isl.Set(
        "[n] -> { [i, j] : 0 <= i < n and 0 <= j < n and 2*i + 2*j = 3 }"
    )
    oracle = IslOracle()
    f_ok = oracle.establish(
        Fact(id="ok_empty", kind="empty", statement="empty", term=Empty(empty_coupled))
    )
    f_ref = oracle.establish(
        Fact(
            id="ref_empty",
            kind="empty",
            statement="nonempty",
            term=Empty(nonempty, labels=("i", "j")),
        )
    )
    f_sub_ref = oracle.establish(
        Fact(
            id="ref_sub",
            kind="subset",
            statement="skew subset",
            term=Subset(skew_a, skew_bad, labels=("i", "j")),
        )
    )
    f_mono_ref = oracle.establish(
        Fact(
            id="ref_mono",
            kind="monotone",
            statement="bad sched",
            term=Monotone(bad_sched, deps, labels=("i", "j")),
        )
    )

    # Direct is_empty on coupled parity set (Tier 4).
    e_true = is_empty(empty_coupled.copy())
    e_false = is_empty(nonempty.copy())

    stats = disk_cache_stats()
    print(json.dumps({
        "sub_ok": [v_sub_ok.ok, v_sub_ok.witness, v_sub_ok.detail],
        "sub_ref": [
            v_sub_ref.ok,
            list(v_sub_ref.witness) if v_sub_ref.witness is not None else None,
            type(v_sub_ref.witness).__name__,
            v_sub_ref.detail,
            v_sub_ref.parameters,
        ],
        "bij_ok": [v_bij_ok.ok, v_bij_ok.detail],
        "bij_ref": [
            v_bij_ref.ok,
            type(v_bij_ref.witness).__name__,
            [list(p) for p in v_bij_ref.witness] if v_bij_ref.witness else None,
            v_bij_ref.detail,
            v_bij_ref.parameters,
        ],
        "bij_on_ref": [v_bij_on_ref.ok, v_bij_on_ref.detail],
        "mono_ok": [v_mono_ok.ok, v_mono_ok.detail],
        "mono_ref": [
            v_mono_ref.ok,
            type(v_mono_ref.witness).__name__,
            v_mono_ref.detail,
            v_mono_ref.parameters,
        ],
        "f_ok": f_ok.status.value,
        "f_ref": [f_ref.status.value, f_ref.provenance.get("witness_text")],
        "f_sub_ref": [
            f_sub_ref.status.value,
            f_sub_ref.provenance.get("witness_text"),
        ],
        "f_mono_ref": [
            f_mono_ref.status.value,
            f_mono_ref.provenance.get("witness_text"),
        ],
        "e_true": e_true,
        "e_false": e_false,
        "session": stats["session"]["isl_verdicts"],
    }))
    """

    env = _clean_env(cache_dir)
    cold = _run_py(probe, env)
    warm = _run_py(probe, env)

    # Discharged verdicts stay discharged.
    assert cold["sub_ok"][0] is True
    assert cold["bij_ok"][0] is True
    assert cold["mono_ok"][0] is True
    assert cold["f_ok"] == "decided"
    assert cold["e_true"] is True
    assert cold["e_false"] is False

    # Refuted verdicts STAY refuted with identical witnesses & tuple types!
    assert cold["sub_ref"][0] is False
    assert cold["sub_ref"][2] == "tuple"
    assert cold["bij_ref"][0] is False
    assert cold["bij_ref"][1] == "tuple"
    assert cold["bij_on_ref"][0] is False
    assert cold["mono_ref"][0] is False
    assert cold["f_ref"][0] == "refuted"
    assert cold["f_sub_ref"][0] == "refuted"
    assert cold["f_mono_ref"][0] == "refuted"

    # Warm process must match every single verdict bit-for-bit AND hit disk cache!
    for key in (
        "sub_ok",
        "sub_ref",
        "bij_ok",
        "bij_ref",
        "bij_on_ref",
        "mono_ok",
        "mono_ref",
        "f_ok",
        "f_ref",
        "f_sub_ref",
        "f_mono_ref",
        "e_true",
        "e_false",
    ):
        assert warm[key] == cold[key], f"mismatch on {key}: {warm[key]} != {cold[key]}"

    assert cold["session"]["writes"] >= 5
    assert warm["session"]["hits"] >= 5
    assert warm["session"]["writes"] == 0


def test_isl_unproved_quota_verdict_is_never_cached(
    isolated_cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An UNPROVED (quota-exceeded) verdict must never be persisted on disk."""
    from loopty.verify.isl_quota import ENV_ISL_MAX_OPS
    from loopty.verify.oracle import is_subset, reset_oracle_fastpath_stats

    reset_oracle_fastpath_stats(clear_cache=True)
    ctx = isl.Context()
    # Non-trivial 3D coupled subtraction that exceeds a tiny max_ops=10 budget.
    cube = isl.Set(
        "{ [i, j, k] : 0 <= i < 20 and 0 <= j < 20 and 0 <= k < 20 }", context=ctx
    )
    holes = isl.Set(
        "{ [i, j, k] : (i + j + k) mod 3 = 0 and (2*i - j + k) mod 5 = 1 }",
        context=ctx,
    )
    monkeypatch.setenv(ENV_ISL_MAX_OPS, "10")
    verdict = is_subset(cube, holes)
    assert verdict.unproved is True
    assert verdict.status == "UNPROVED"
    assert loopty.disk_cache_stats()["tiers"]["isl_verdicts"]["entries"] == 0

    # Restoring normal quota must compute and cache the true refuted verdict.
    monkeypatch.delenv(ENV_ISL_MAX_OPS, raising=False)
    verdict2 = is_subset(cube, holes)
    assert verdict2.unproved is False
    assert verdict2.ok is False
    assert loopty.disk_cache_stats()["tiers"]["isl_verdicts"]["entries"] >= 1


# ---------------------------------------------------------------------------
# Concurrent multi-process safety
# ---------------------------------------------------------------------------


def test_concurrent_multiprocess_writers_produce_no_corruption(
    tmp_path: Path,
) -> None:
    """Six parallel processes writing the same artifacts stay atomic & clean."""
    cache_dir = tmp_path / "concurrent_cache"
    worker_code = """
    from __future__ import annotations
    import json, numpy as np
    import islpy as isl
    from loopty import Arr, Fin, Real, Schedule, emit_code, kernel, reduce_sum
    from loopty.schedule.guards import DispatchSchedule
    from loopty.verify.oracle import is_subset

    @kernel
    def gemm_small(
        a: Arr[Fin[m], Fin[k], Real],
        b: Arr[Fin[k], Fin[n], Real],
        c: Arr[Fin[m], Fin[n], Real],
    ):
        for i, j in c.dom:
            c[i, j] = reduce_sum(a[i, r] * b[r, j] for r in a.dom[1])

    s = Schedule(gemm_small).split(gemm_small.i, 2).split(gemm_small.j, 2)
    code = emit_code(s)
    comp = s.compiled()
    disp = DispatchSchedule(branches=(), fallback=s).compile_c()

    rng = np.random.default_rng(7)
    a = rng.standard_normal((8, 6))
    b = rng.standard_normal((6, 8))
    c1 = np.zeros((8, 8))
    c2 = np.zeros((8, 8))
    comp(a=a, b=b, c=c1)
    disp(a=a, b=b, c=c2)
    want = a @ b
    assert np.allclose(c1, want)
    assert np.allclose(c2, want)

    # Also hammer ISL verdict disk cache concurrently.
    sa = isl.Set("[n] -> { [i, j] : 0 <= i < n and 0 <= j < n and i + j < n }")
    sb = isl.Set("[n] -> { [i, j] : 0 <= i < n and 0 <= j < n and i + j < n + 1 }")
    assert is_subset(sa, sb).ok is True

    print(json.dumps({"ok": True, "code_len": len(code)}))
    """
    env = _clean_env(cache_dir)
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", textwrap.dedent(worker_code)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        for _ in range(6)
    ]
    results = []
    for p in procs:
        out, err = p.communicate(timeout=180)
        assert p.returncode == 0, f"worker failed:\nSTDOUT:\n{out}\nSTDERR:\n{err}"
        results.append(json.loads(out.strip().splitlines()[-1]))

    assert all(r["ok"] for r in results)
    assert len({r["code_len"] for r in results}) == 1

    # No leftover temporary files anywhere under cache_dir.
    leftover = [
        p
        for p in cache_dir.rglob("*")
        if p.is_file() and p.name.startswith(".") and p.name.endswith((".tmp", ".part"))
    ]
    assert leftover == []

    # Every stored JSON file must parse cleanly.
    for jpath in cache_dir.rglob("*.json"):
        json.loads(jpath.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Bounded LRU eviction
# ---------------------------------------------------------------------------


def test_bounded_lru_eviction_and_max_mb_cap(
    isolated_cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Oldest-mtime entries are evicted first, including native .so sidecars."""
    # Create 4 emitted_code entries and 2 native_libs entries with staggered mtimes.
    src_bin = isolated_cache / "_src.so"
    isolated_cache.mkdir(parents=True, exist_ok=True, mode=0o700)
    src_bin.write_bytes(b"X" * 4096)

    now = time.time()
    keys_code = [f"{i:048x}" for i in range(1, 5)]
    for idx, k in enumerate(keys_code):
        assert _disk_cache.put_emitted_code(k, "A" * 2048, target="c")
        p = isolated_cache / "emitted_code" / k[:2] / f"{k}.json"
        t = now - (1000 - idx * 100)
        os.utime(p, (t, t))

    lib_old = f"{10:048x}"
    lib_new = f"{11:048x}"
    p_old = _disk_cache.put_native_lib(lib_old, src_bin, meta={"fn": "old"})
    p_new = _disk_cache.put_native_lib(lib_new, src_bin, meta={"fn": "new"})
    assert p_old is not None and p_new is not None
    # Make lib_old the very oldest entry, and lib_new the very newest entry.
    os.utime(p_old, (now - 5000, now - 5000))
    os.utime(p_old.with_suffix(".meta.json"), (now - 5000, now - 5000))
    os.utime(p_new, (now + 100, now + 100))
    os.utime(p_new.with_suffix(".meta.json"), (now + 100, now + 100))
    src_bin.unlink()

    before = loopty.disk_cache_stats()
    assert before["total_entries"] == 6
    assert before["total_bytes"] > 12_000

    # Cap to 9_000 bytes: oldest entries (lib_old + oldest code entries) evicted;
    # lib_new and newest code entry must survive!
    ev = _disk_cache.evict_lru(max_bytes=9_000)
    assert ev["evicted_entries"] >= 2
    assert ev["remaining_bytes"] <= 9_000
    assert not p_old.exists()
    assert not p_old.with_suffix(".meta.json").exists()
    assert p_new.exists()
    assert (
        isolated_cache / "emitted_code" / keys_code[-1][:2] / f"{keys_code[-1]}.json"
    ).exists()

    # Automatic eviction via LOOPTY_CACHE_MAX_MB on large writes.
    monkeypatch.setenv("LOOPTY_CACHE_MAX_MB", "0.01")  # ~10 KiB cap
    for idx in range(100, 108):
        k = f"{idx:048x}"
        assert _disk_cache.put_emitted_code(k, "B" * 3000, target="c")
    after = loopty.disk_cache_stats()
    assert after["total_bytes"] <= int(0.01 * 1024 * 1024)


# ---------------------------------------------------------------------------
# End-to-end cross-process cold-vs-warm speedup benchmark
# ---------------------------------------------------------------------------


def test_cross_process_cold_vs_warm_speedup_real_kernels(tmp_path: Path) -> None:
    """Verify real end-to-end cross-process speedup on linear, MHA, GEMM, SpMV."""
    cache_dir = tmp_path / "bench_cache"
    probe = """
    from __future__ import annotations
    import json, time
    import numpy as np
    import islpy as isl
    from loopty import (
        Arr,
        Fin,
        Ragged,
        Real,
        Schedule,
        disk_cache_stats,
        emit_code,
        kernel,
        reduce_sum,
    )
    from loopty.schedule.guards import DispatchSchedule
    from loopty.verify.oracle import is_monotone, is_subset
    from loopty.stdlib import ml

    @kernel
    def gemm(
        a: Arr[Fin[m], Fin[k], Real],
        b: Arr[Fin[k], Fin[n], Real],
        c: Arr[Fin[m], Fin[n], Real],
    ):
        for i, j in c.dom:
            c[i, j] = reduce_sum(a[i, r] * b[r, j] for r in a.dom[1])

    @kernel
    def spmv(
        col: Arr[Fin[m], Ragged["csr"], Fin[n]],
        val: Arr[Fin[m], Ragged["csr"], Real],
        x: Arr[Fin[n], Real],
        y: Arr[Fin[m], Real],
    ):
        for i in y.dom:
            y[i] = reduce_sum(val[i, p] * x[col[i, p]] for p in val[i].dom)

    def run():
        # Trace kernels into Terms before timing lowering/codegen/compile work.
        lin64 = ml.linear.specialize(T=np.float64)
        mha64 = ml.multi_head_attention.specialize(T=np.float64)
        _ = lin64.term
        _ = mha64.term
        _ = gemm.term
        _ = spmv.term

        t_total_start = time.perf_counter()

        # 1. ml.linear (tiled + emit_code + compile_c + compiled)
        t0 = time.perf_counter()
        s_lin = Schedule(lin64).split(lin64.p, 4).split(lin64.o, 4).split(lin64.j, 4)
        code_lin = emit_code(s_lin)
        nc_lin = DispatchSchedule(branches=(), fallback=s_lin).compile_c()
        t_lin = time.perf_counter() - t0

        # 2. ml.multi_head_attention (emit_code + compiled + run)
        t0 = time.perf_counter()
        s_mha = Schedule(mha64)
        code_mha = emit_code(s_mha)
        comp_mha = s_mha.compiled()
        q_arr = np.zeros((2, 4, 8), dtype=np.float64)
        k_arr = np.zeros((2, 4, 8), dtype=np.float64)
        v_arr = np.zeros((2, 4, 8), dtype=np.float64)
        out_arr = np.zeros((2, 4, 8), dtype=np.float64)
        comp_mha(q=q_arr, k=k_arr, v=v_arr, inv_sqrt_d=1.0 / 8**0.5, out=out_arr)
        t_mha = time.perf_counter() - t0

        # 3. GEMM (tiled + emit_code + compile_c + numerical check)
        t0 = time.perf_counter()
        s_gemm = Schedule(gemm).split(gemm.i, 4).split(gemm.j, 4).split(gemm.r, 4)
        code_gemm = emit_code(s_gemm)
        nc_gemm = DispatchSchedule(branches=(), fallback=s_gemm).compile_c()
        t_gemm = time.perf_counter() - t0

        # 4. SpMV (split + emit_code + compiled)
        t0 = time.perf_counter()
        s_spmv = Schedule(spmv).split(spmv.i, 4)
        code_spmv = emit_code(s_spmv)
        comp_spmv = s_spmv.compiled()
        t_spmv = time.perf_counter() - t0

        # 5. Tier 4 ISL obligations (coupled subset + monotone)
        t0 = time.perf_counter()
        sa = isl.Set("[n] -> { [i, j] : 0 <= i < n and 0 <= j < n and i + j < n }")
        sb = isl.Set("[n] -> { [i, j] : 0 <= i < n and 0 <= j < n and i + j < n + 2 }")
        assert is_subset(sa, sb).ok is True
        deps = isl.Map(
            "[n] -> { [i, j] -> [i + 1, j - 1] : "
            "0 <= i < n - 1 and 1 <= j < n and i + j < n }"
        )
        sched = isl.Map(
            "[n] -> { [i, j] -> [i + j, i] : 0 <= i < n and 0 <= j < n }"
        )
        assert is_monotone(sched, deps).ok is True
        t_isl = time.perf_counter() - t0

        t_total = time.perf_counter() - t_total_start

        # Verify numerical correctness of cached binaries.
        rng = np.random.default_rng(42)
        a_arr = rng.standard_normal((8, 8))
        b_arr = rng.standard_normal((8, 8))
        c_arr = np.zeros((8, 8))
        nc_gemm(a=a_arr, b=b_arr, c=c_arr)
        assert np.allclose(c_arr, a_arr @ b_arr)

        x_in = rng.standard_normal((4, 8))
        w_in = rng.standard_normal((6, 8))
        bias = rng.standard_normal(6)
        y_out = np.zeros((4, 6))
        nc_lin(x=x_in, w=w_in, b=bias, out=y_out)
        assert np.allclose(y_out, x_in @ w_in.T + bias)

        # Verify zero REFUTED facts across all schedules.
        for s in (s_lin, s_mha, s_gemm, s_spmv):
            refuted = [f for f in s.facts() if f.status.value == "refuted"]
            assert refuted == [], refuted

        print(json.dumps({
            "lin_ms": round(t_lin * 1000, 2),
            "mha_ms": round(t_mha * 1000, 2),
            "gemm_ms": round(t_gemm * 1000, 2),
            "spmv_ms": round(t_spmv * 1000, 2),
            "isl_ms": round(t_isl * 1000, 2),
            "total_ms": round(t_total * 1000, 2),
            "code_lens": [len(code_lin), len(code_mha), len(code_gemm), len(code_spmv)],
            "mha_cached": s_mha.cached,
            "session": disk_cache_stats()["session"],
        }))

    run()
    """
    env = _clean_env(cache_dir)
    cold = _run_py(probe, env)
    warm = _run_py(probe, env)

    assert warm["code_lens"] == cold["code_lens"]
    assert cold["mha_cached"] is False
    assert warm["mha_cached"] is True
    assert warm["session"]["native_libs"]["hits"] >= 4
    assert warm["session"]["native_libs"]["writes"] == 0
    assert warm["session"]["emitted_code"]["hits"] >= 4
    assert warm["session"]["emitted_code"]["writes"] == 0
    assert warm["session"]["isl_verdicts"]["hits"] >= 2
    assert warm["session"]["isl_verdicts"]["writes"] == 0

    speedup = cold["total_ms"] / max(warm["total_ms"], 0.01)
    gemm_speedup = cold["gemm_ms"] / max(warm["gemm_ms"], 0.01)
    spmv_speedup = cold["spmv_ms"] / max(warm["spmv_ms"], 0.01)
    # Conservative CI-safe floors (typical speedup is 5x-9x) to avoid noise on
    # contended runners while catching any cache-miss regression immediately.
    assert speedup >= 2.0, (
        f"expected >= 2.0x overall speedup, got {speedup:.2f}x ({cold} vs {warm})"
    )
    assert gemm_speedup >= 3.0, (
        f"expected >= 3.0x GEMM speedup, got {gemm_speedup:.2f}x"
    )
    assert spmv_speedup >= 2.5, (
        f"expected >= 2.5x SpMV speedup, got {spmv_speedup:.2f}x"
    )
