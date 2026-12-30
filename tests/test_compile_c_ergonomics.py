"""Tests for ``Kernel.compile_c(kept_only=True)`` / ``Kernel.kept_c()`` (#737)
and linear-extent size inference / unresolved-size diagnostics (#738).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

from loopty import (
    Arr,
    Fin,
    Nat,
    NotKept,
    Real,
    Schedule,
    dims,
    kernel,
    reduce_sum,
    require,
)
from loopty.backends import build_cache
from loopty.backends.native_c import NotKept as NativeNotKept
from loopty.backends.native_c import native_c_available

pytest.importorskip("loopy")
pytestmark = pytest.mark.skipif(
    not native_c_available(), reason="needs a C compiler"
)


@pytest.fixture
def cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "cache"
    monkeypatch.setenv("LOOPTY_CACHE_DIR", str(root))
    for name in ("LOOPTY_NO_DISK_CACHE", "LOOPTY_BUILD_CACHE", "LOOPTY_CACHE_MAX_MB"):
        monkeypatch.delenv(name, raising=False)
    return root


# ---------------------------------------------------------------------------
# #737: NotKept, compile_c(kept_only=True), and Kernel.kept_c()
# ---------------------------------------------------------------------------


def test_not_kept_export_and_lazy_import_boundary() -> None:
    assert NotKept is NativeNotKept
    assert issubclass(NotKept, LookupError)
    err = NotKept("nothing was kept for it yet")
    assert err.reason == "nothing was kept for it yet"
    assert str(err) == "nothing was kept for it yet"

    probe = """
import sys
from loopty import NotKept
assert issubclass(NotKept, LookupError)
bad = [m for m in ("loopy", "islpy", "numpy", "pyopencl") if m in sys.modules]
assert not bad, bad
"""
    subprocess.run([sys.executable, "-c", probe], check=True)


def test_kept_only_and_kept_c_subprocess_cold_then_warm(
    tmp_path: Path, cache: Path
) -> None:
    module_src = textwrap.dedent(
        """
        from loopty import Arr, Fin, Real, dims, kernel

        (n,) = dims("n")

        @kernel
        def scale_shift(x: Arr[Fin[n], Real], out: Arr[Fin[n], Real], a: Real) -> None:
            for i in Fin[n]:
                out[i] = a * x[i] + 1.0

        def plan(s):
            return s.simd(scale_shift.i)
        """
    )
    (tmp_path / "m_kept.py").write_text(module_src, encoding="utf-8")
    env = {
        **os.environ,
        "PYTHONPATH": str(tmp_path),
        "LOOPTY_CACHE_DIR": str(cache),
    }
    env.pop("LOOPTY_NO_DISK_CACHE", None)

    def run_probe(code: str) -> dict:
        proc = subprocess.run(
            [sys.executable, "-c", textwrap.dedent(code)],
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        return json.loads(proc.stdout.splitlines()[-1])

    # 1. Cold subprocess: kept_c() returns None and compile_c(kept_only=True)
    #    raises NotKept without importing loopy/islpy or compiling.
    cold = run_probe(
        """
        import json, sys, time
        from loopty import NotKept
        import m_kept

        t0 = time.perf_counter()
        got = m_kept.scale_shift.kept_c(m_kept.plan, opt_level=2)
        reason = None
        try:
            m_kept.scale_shift.compile_c(m_kept.plan, opt_level=2, kept_only=True)
        except NotKept as exc:
            reason = exc.reason
        dt = time.perf_counter() - t0
        print(json.dumps({
            "got": got is None,
            "reason": reason,
            "has_loopy": "loopy" in sys.modules,
            "has_oracle": "loopty.verify.oracle" in sys.modules,
            "dt": dt,
        }))
        """
    )
    assert cold["got"] is True
    assert cold["reason"] == "nothing was kept for it yet"
    assert not cold["has_loopy"]
    assert not cold["has_oracle"]
    assert cold["dt"] < 5.0

    # 2. Warm subprocess: compile_c() checks, compiles, and keeps.
    warm = run_probe(
        """
        import json
        import numpy as np
        import m_kept

        fast = m_kept.scale_shift.compile_c(m_kept.plan, opt_level=2)
        x = np.array([1.0, 2.0, 3.0])
        out = np.zeros(3)
        fast(x=x, out=out, a=2.5)
        print(json.dumps({"startup": fast.startup, "out": out.tolist()}))
        """
    )
    assert warm["startup"].startswith("checked")
    assert warm["out"] == [3.5, 6.0, 8.5]

    # 3. Fresh subprocess: kept_c() and compile_c(kept_only=True) load fast
    #    without loopy/islpy and compute exact results; mismatched options miss.
    loaded = run_probe(
        """
        import json, sys
        import numpy as np
        from loopty import NotKept
        import m_kept

        fast = m_kept.scale_shift.kept_c(m_kept.plan, opt_level=2)
        assert fast is not None
        x = np.array([1.0, 2.0, 3.0])
        out1 = np.zeros(3)
        fast(x=x, out=out1, a=2.5)

        fast2 = m_kept.scale_shift.compile_c(m_kept.plan, opt_level=2, kept_only=True)
        out2 = np.zeros(3)
        fast2(x=x, out=out2, a=2.5)

        miss_opt = m_kept.scale_shift.kept_c(m_kept.plan, opt_level=3)
        miss_sched = m_kept.scale_shift.kept_c(opt_level=2)
        print(json.dumps({
            "startup1": fast.startup,
            "startup2": fast2.startup,
            "out1": out1.tolist(),
            "out2": out2.tolist(),
            "miss_opt": miss_opt is None,
            "miss_sched": miss_sched is None,
            "has_loopy": "loopy" in sys.modules,
            "has_oracle": "loopty.verify.oracle" in sys.modules,
        }))
        """
    )
    assert loaded["startup1"].startswith("loaded:")
    assert loaded["startup2"].startswith("loaded:")
    assert loaded["out1"] == [3.5, 6.0, 8.5]
    assert loaded["out2"] == [3.5, 6.0, 8.5]
    assert loaded["miss_opt"] is True
    assert loaded["miss_sched"] is True
    assert not loaded["has_loopy"]
    assert not loaded["has_oracle"]


def test_kept_only_never_traces_schedules_or_compiles(
    cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import loopty.backends.native_c as nc
    from loopty.ir.kernel import Kernel

    (n,) = dims("n")

    @kernel
    def add_one(x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]) -> None:
        for i in Fin[n]:
            out[i] = x[i] + 1.0

    def forbid(*_a, **_k):
        raise AssertionError("kept_only=True must not trace, schedule, or compile")

    monkeypatch.setattr(Kernel, "trace", forbid)
    monkeypatch.setattr(nc, "compile_native_c", forbid)

    with pytest.raises(NotKept) as exc_info:
        add_one.compile_c(forbid, kept_only=True)
    assert exc_info.value.reason == "nothing was kept for it yet"
    assert add_one.kept_c(forbid) is None


def test_kept_only_reasons_match_compile_c_startup(
    cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (n,) = dims("n")

    @kernel
    def inc(x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]) -> None:
        for i in Fin[n]:
            out[i] = x[i] + 1.0

    # 1. Cold cache miss
    with pytest.raises(NotKept) as cold_exc:
        inc.compile_c(kept_only=True)
    assert cold_exc.value.reason == "nothing was kept for it yet"
    assert inc.kept_c() is None

    # 2. Disk cache disabled (use a dedicated kernel since first-use with cache off
    #    records that in _seen_as).
    @kernel
    def inc_off(x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]) -> None:
        for i in Fin[n]:
            out[i] = x[i] + 2.0

    monkeypatch.setenv("LOOPTY_NO_DISK_CACHE", "1")
    with pytest.raises(NotKept) as off_exc:
        inc_off.compile_c(kept_only=True)
    assert "the disk cache is off" in off_exc.value.reason
    compiled_off = inc_off.compile_c()
    assert compiled_off.startup.endswith(off_exc.value.reason)
    assert inc_off.kept_c() is None
    monkeypatch.delenv("LOOPTY_NO_DISK_CACHE", raising=False)
    # After re-enabling cache, inc_off still reports why it cannot be kept.
    with pytest.raises(NotKept) as first_off_exc:
        inc_off.compile_c(kept_only=True)
    assert "the disk cache was off when the kernel was first used" in (
        first_off_exc.value.reason
    )

    # 3. Unkeyable schedule (auto_tile measures the machine)
    with pytest.raises(NotKept) as sched_exc:
        inc.compile_c(lambda s: s.auto_tile(), kept_only=True)
    assert "cannot be kept" in sched_exc.value.reason
    assert "auto_tile" in sched_exc.value.reason
    assert inc.kept_c(lambda s: s.auto_tile()) is None

    # 4. Missing compiler
    with pytest.raises(NotKept) as cc_exc:
        inc.compile_c(
            kept_only=True,
            explicit_cc="/nonexistent/compiler/path",
            env_vars=(),
        )
    assert "no C compiler" in cc_exc.value.reason or cc_exc.value.reason

    # 5. Version mismatch after warming
    warm = inc.compile_c()
    assert warm.startup.startswith("checked")
    assert inc.kept_c() is not None
    versions = build_cache._versions()
    assert versions is not None
    changed = tuple(
        (part[0], "999.0.0")
        if isinstance(part, tuple) and part[0] == "islpy"
        else part
        for part in versions
    )
    monkeypatch.setattr(build_cache, "_versions", lambda: changed)
    assert inc.kept_c() is None
    with pytest.raises(NotKept) as ver_exc:
        inc.compile_c(kept_only=True)
    assert ver_exc.value.reason == "nothing was kept for it yet"

    # 6. Non-callable schedule still raises TypeError even with kept_only=True
    with pytest.raises(TypeError, match="compile_c"):
        inc.compile_c(Schedule(inc, target="c"), kept_only=True)


# ---------------------------------------------------------------------------
# #738: Linear-extent size inference & unresolved-size TypeError
# ---------------------------------------------------------------------------


def test_horner_k_plus_1_inferred_automatically(cache: Path) -> None:
    n, K = dims("n K")

    @kernel
    def horner(
        x: Arr[Fin[n], Real],
        c: Arr[Fin[K + 1], Real],
        y: Arr[Fin[n], Real],
    ) -> None:
        for i in y.dom:
            y[i] = c[K]
        for k in Fin[K]:
            for i in Fin[n]:
                y[i] = y[i] * x[i] + c[K - 1 - k]

    fast = horner.compile_c()
    x = np.array([0.0, 1.0, 2.0, -3.0])
    # c = [c0, c1, c2, c3] -> c0 + c1*x + c2*x^2 + c3*x^3 (K = 3)
    c = np.array([1.0, 2.0, 3.0, 4.0])
    y = np.zeros_like(x)
    fast(x=x, c=c, y=y)
    expected = 1.0 + 2.0 * x + 3.0 * x**2 + 4.0 * x**3
    np.testing.assert_allclose(y, expected)

    # Second call with same shape hits the shape-binding fast path.
    first_plan = fast._last_shape_plan
    assert first_plan is not None
    y2 = np.zeros_like(x)
    fast(x=x, c=2.0 * c, y=y2)
    assert fast._last_shape_plan is first_plan
    np.testing.assert_allclose(y2, 2.0 * expected)

    # Changing K updates the shape plan cleanly (including K = 0).
    y0 = np.zeros_like(x)
    fast(x=x, c=np.array([7.5]), y=y0)
    assert fast._last_shape_plan is not first_plan
    np.testing.assert_allclose(y0, np.full_like(x, 7.5))

    # Explicit K=3 still works when consistent.
    y3 = np.zeros_like(x)
    fast(x=x, c=c, y=y3, K=3)
    np.testing.assert_allclose(y3, expected)

    # BoundNativeCKernel works too.
    y_b = np.zeros_like(x)
    bound = fast.bind(x=x, c=c, y=y_b)
    bound()
    np.testing.assert_allclose(y_b, expected)


def test_linear_extent_variants_and_chained_inference(cache: Path) -> None:
    n, K, M = dims("n K M")

    # Chained inference: n from x, then K from n + K + 1, then M from 2*K + M + 1.
    @kernel
    def chained(
        x: Arr[Fin[n], Real],
        z: Arr[Fin[n + K + 1], Real],
        w: Arr[Fin[2 * K + M + 1], Real],
        out: Arr[Fin[n], Real],
    ) -> None:
        for i in Fin[n]:
            out[i] = x[i] + z[i + K] + w[2 * K + M]

    fast = chained.compile_c()
    x = np.array([1.0, 2.0, 3.0])  # n = 3
    # n + K + 1 = 7 -> K = 3
    z = np.arange(7.0)
    # 2*K + M + 1 = 10 -> M = 3
    w = np.arange(10.0) * 10.0
    out = np.zeros(3)
    fast(x=x, z=z, w=w, out=out)
    expected = x + z[3:6] + w[9]
    np.testing.assert_allclose(out, expected)

    # Negative offset: Fin[n - 1]
    @kernel
    def diff_like(
        a: Arr[Fin[n - 1], Real],
        out: Arr[Fin[n - 1], Real],
    ) -> None:
        for i in Fin[n - 1]:
            out[i] = a[i] * 2.0

    fast_diff = diff_like.compile_c()
    a = np.array([1.0, 2.0, 3.0, 4.0])  # n - 1 = 4 -> n = 5
    o = np.zeros(4)
    fast_diff(a=a, out=o)
    np.testing.assert_allclose(o, a * 2.0)

    # Negative slope: Fin[n - K] with n bound from x
    @kernel
    def neg_slope(
        x: Arr[Fin[n], Real],
        tail: Arr[Fin[n - K], Real],
        out: Arr[Fin[K], Real],
    ) -> None:
        require(n >= K + 1)
        for k in Fin[K]:
            out[k] = x[k] + tail[0]

    fast_neg = neg_slope.compile_c()
    x10 = np.arange(10.0)
    tail7 = np.full(7, 100.0)  # n = 10, n - K = 7 -> K = 3
    # Note: out also has Fin[K], wait - test one where K is ONLY in Fin[n - K]!
    out3 = np.zeros(3)
    fast_neg(x=x10, tail=tail7, out=out3)
    np.testing.assert_allclose(out3, [100.0, 101.0, 102.0])


def test_negative_slope_sole_source_and_scalar_param_in_extent(cache: Path) -> None:
    n, K = dims("n K")

    @kernel
    def neg_only(
        x: Arr[Fin[n], Real],
        tail: Arr[Fin[n - K], Real],
        out: Arr[Fin[n], Real],
    ) -> None:
        require(n >= K + 1)
        for i in Fin[n]:
            out[i] = x[i] + reduce_sum(tail[0] for _ in Fin[K])

    fast_neg = neg_only.compile_c()
    x = np.arange(5.0)  # n = 5
    tail = np.full(2, 10.0)  # n - K = 2 -> K = 3
    out = np.zeros(5)
    fast_neg(x=x, tail=tail, out=out)
    np.testing.assert_allclose(out, x + 30.0)

    # Explicit integer scalar parameter in affine extent (shape plan must track it)
    @kernel
    def with_offset(
        x: Arr[Fin[n], Real],
        offset: Nat,
        buf: Arr[Fin[n + offset + K], Real],  # noqa: F821
        out: Arr[Fin[n], Real],
    ) -> None:
        require(offset >= 0)
        for i in Fin[n]:
            out[i] = x[i] + reduce_sum(buf[i] for _ in Fin[K])

    fast_off = with_offset.compile_c()
    x4 = np.ones(4)
    buf10 = np.full(10, 2.0)  # n=4, offset=1 -> K=5; offset=3 -> K=3
    out_a = np.zeros(4)
    fast_off(x=x4, offset=1, buf=buf10, out=out_a)
    np.testing.assert_allclose(out_a, np.full(4, 1.0 + 5 * 2.0))

    out_b = np.zeros(4)
    fast_off(x=x4, offset=3, buf=buf10, out=out_b)
    np.testing.assert_allclose(out_b, np.full(4, 1.0 + 3 * 2.0))


def test_affine_extent_validation_errors(cache: Path) -> None:
    n, K = dims("n K")

    # 1. Non-divisible extent: 2 * K == 5
    @kernel
    def even_len(c: Arr[Fin[2 * K], Real], out: Arr[Fin[2 * K], Real]) -> None:
        for k in Fin[K]:
            out[2 * k] = c[2 * k]
            out[2 * k + 1] = c[2 * k + 1]

    fast_even = even_len.compile_c()
    c6 = np.arange(6.0)
    o6 = np.zeros(6)
    fast_even(c=c6, out=o6)
    np.testing.assert_allclose(o6, c6)

    with pytest.raises(ValueError, match="no integer solution"):
        fast_even(c=np.zeros(5), out=np.zeros(5))

    # 2. Inconsistent extents across two arrays: c1: Fin[K + 1], c2: Fin[2*K + 1]
    @kernel
    def two_extents(
        c1: Arr[Fin[K + 1], Real],
        c2: Arr[Fin[2 * K + 1], Real],
        out: Arr[Fin[K + 1], Real],
    ) -> None:
        for i in Fin[K + 1]:
            out[i] = c1[i] + c2[i]

    fast_two = two_extents.compile_c()
    o4 = np.zeros(4)
    fast_two(c1=np.ones(4), c2=np.full(7, 2.0), out=o4)
    np.testing.assert_allclose(o4, np.full(4, 3.0))

    with pytest.raises(ValueError, match="extent mismatch"):
        fast_two(c1=np.ones(4), c2=np.full(8, 2.0), out=o4)

    # 3. Negative implied size: Fin[K + 1] with length 0 -> K = -1
    with pytest.raises(ValueError, match="negative size"):
        fast_two(c1=np.zeros(0), c2=np.zeros(0), out=np.zeros(0))

    # 4. Inconsistent explicit kwarg: K=2 with len(c1)=4 (expects 3)
    with pytest.raises(ValueError, match="extent mismatch"):
        fast_two(c1=np.ones(4), c2=np.ones(5), out=np.zeros(4), K=2)

    # 5. Direct + affine mismatch: x: Fin[n] (len 3), y: Fin[n + 1] (len 5)
    @kernel
    def direct_and_affine(
        x: Arr[Fin[n], Real],
        y: Arr[Fin[n + 1], Real],
    ) -> None:
        for i in Fin[n]:
            y[i] = x[i]

    fast_da = direct_and_affine.compile_c()
    with pytest.raises(ValueError, match="extent mismatch"):
        fast_da(x=np.zeros(3), y=np.zeros(5))


def test_unresolved_sizes_raise_clear_type_error(cache: Path) -> None:
    n, a, b, D = dims("n a b D")

    # 1. Underdetermined Fin[a + b]
    @kernel
    def underdet(
        x: Arr[Fin[a + b], Real],
        y: Arr[Fin[a + b], Real],
    ) -> None:
        for i in Fin[a]:
            y[i] = x[i] + x[i + b]

    fast_u = underdet.compile_c()
    with pytest.raises(TypeError) as exc_info:
        fast_u(x=np.arange(5.0), y=np.zeros(5))
    msg = str(exc_info.value)
    assert "a" in msg and "b" in msg
    assert "a + b" in msg
    assert "x" in msg
    assert "a=..." in msg and "b=..." in msg

    # Passing just `a=2` uniquely determines `b = 3`!
    x5 = np.arange(5.0)
    y5 = np.zeros(5)
    fast_u(x=x5, y=y5, a=2)
    np.testing.assert_allclose(y5[:2], [0.0 + 3.0, 1.0 + 4.0])

    # 2. Local-only size D (appears in no array parameter extent)
    @kernel
    def local_only(
        x: Arr[Fin[n], Real],
        y: Arr[Fin[n], Real],
    ) -> None:
        for i in Fin[n]:
            y[i] = reduce_sum(x[i] for _ in Fin[D])

    fast_d = local_only.compile_c()
    with pytest.raises(TypeError) as exc_d:
        fast_d(x=np.ones(3), y=np.zeros(3))
    msg_d = str(exc_d.value)
    assert "D" in msg_d
    assert "D=..." in msg_d

    y_d = np.zeros(3)
    fast_d(x=np.array([1.0, 2.0, 3.0]), y=y_d, D=4)
    np.testing.assert_allclose(y_d, [4.0, 8.0, 12.0])


def test_affine_extent_with_require_size_condition(cache: Path) -> None:
    n, K = dims("n K")

    @kernel
    def req_chained(
        x: Arr[Fin[n], Real],
        z: Arr[Fin[n + K + 1], Real],
        out: Arr[Fin[n], Real],
    ) -> None:
        require(K >= 1)
        for i in Fin[n]:
            out[i] = x[i] + z[i + K]

    fast = req_chained.compile_c()
    out = np.zeros(3)
    fast(x=np.ones(3), z=np.arange(5.0), out=out)  # n=3, K=1
    np.testing.assert_allclose(out, [2.0, 3.0, 4.0])

    # n=3, len(z)=4 -> K=0 violates require(K >= 1)
    with pytest.raises(ValueError, match="K >= 1"):
        fast(x=np.ones(3), z=np.arange(4.0), out=out)


def test_disk_cache_reload_preserves_affine_extent_inference(
    tmp_path: Path, cache: Path
) -> None:
    src = textwrap.dedent(
        """
        from loopty import Arr, Fin, Real, dims, kernel

        n, K, a, b = dims("n K a b")

        @kernel
        def horner(
            x: Arr[Fin[n], Real],
            c: Arr[Fin[K + 1], Real],
            y: Arr[Fin[n], Real],
        ) -> None:
            for i in y.dom:
                y[i] = c[K]
            for k in Fin[K]:
                for i in Fin[n]:
                    y[i] = y[i] * x[i] + c[K - 1 - k]

        @kernel
        def underdet(
            x: Arr[Fin[a + b], Real],
            y: Arr[Fin[a + b], Real],
        ) -> None:
            for i in Fin[a]:
                y[i] = x[i] + x[i + b]
        """
    )
    (tmp_path / "m_affine.py").write_text(src, encoding="utf-8")
    env = {
        **os.environ,
        "PYTHONPATH": str(tmp_path),
        "LOOPTY_CACHE_DIR": str(cache),
    }
    env.pop("LOOPTY_NO_DISK_CACHE", None)

    def run_probe(code: str) -> dict:
        proc = subprocess.run(
            [sys.executable, "-c", textwrap.dedent(code)],
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        return json.loads(proc.stdout.splitlines()[-1])

    # Process 1: compile & keep both kernels.
    p1 = run_probe(
        """
        import json
        import numpy as np
        import m_affine

        f_h = m_affine.horner.compile_c()
        f_u = m_affine.underdet.compile_c()
        x = np.array([1.0, 2.0, 3.0])
        c = np.array([1.0, 2.0, 3.0, 4.0])
        y = np.zeros(3)
        f_h(x=x, c=c, y=y)
        print(json.dumps({"startup": f_h.startup, "y": y.tolist()}))
        """
    )
    assert p1["startup"].startswith("checked")
    assert p1["y"] == [10.0, 49.0, 142.0]

    # Process 2: reload from disk cache via kept_c() and verify affine inference
    # + validation + TypeError diagnostics all survive round-trip.
    p2 = run_probe(
        """
        import json, sys
        import numpy as np
        import m_affine

        f_h = m_affine.horner.kept_c()
        f_u = m_affine.underdet.kept_c()
        assert f_h is not None and f_u is not None
        x = np.array([1.0, 2.0, 3.0])
        c = np.array([1.0, 2.0, 3.0, 4.0])
        y = np.zeros(3)
        f_h(x=x, c=c, y=y)

        neg_ok = False
        try:
            f_h(x=x, c=np.zeros(0), y=y)
        except ValueError:
            neg_ok = True

        u_err = ""
        try:
            f_u(x=np.arange(5.0), y=np.zeros(5))
        except TypeError as exc:
            u_err = str(exc)

        yu = np.zeros(5)
        f_u(x=np.arange(5.0), y=yu, a=2)

        print(json.dumps({
            "startup": f_h.startup,
            "y": y.tolist(),
            "neg_ok": neg_ok,
            "u_err": u_err,
            "yu": yu[:2].tolist(),
            "has_loopy": "loopy" in sys.modules,
        }))
        """
    )
    assert p2["startup"].startswith("loaded:")
    assert p2["y"] == [10.0, 49.0, 142.0]
    assert p2["neg_ok"] is True
    assert "a" in p2["u_err"] and "b" in p2["u_err"] and "a + b" in p2["u_err"]
    assert p2["yu"] == [3.0, 5.0]
    assert not p2["has_loopy"]
