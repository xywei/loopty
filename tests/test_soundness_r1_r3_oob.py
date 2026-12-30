# SPDX-License-Identifier: MIT
"""Regression tests for multi-index bounds, AOT call-time checks, FTZ origin
preservation, and compile() option validation (#1071, #1072, #1073).
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

from loopty import Arr, DType, Fin, Int, Real, Schedule, StageBundle, dims, kernel
from loopty.backends.aot import AOTLibrary, build_library
from loopty.verify.decided import UndecidedBuild, basis_of

_n, _m, _k = dims("n m k")
_T = DType("T", default=Real, kind="floating")


@kernel(non_polyhedral=True)
def _add_two_indirect(
    x: Arr[Fin[_m], Real],
    p: Arr[Fin[_n], Int],
    q: Arr[Fin[_n], Int],
    y: Arr[Fin[_n], Real],
):
    for i in y.dom:
        y[i] = x[p[i]] + x[q[i]]


@kernel(non_polyhedral=True)
def _add_three_indirect(
    x: Arr[Fin[_m], Real],
    p: Arr[Fin[_n], Int],
    q: Arr[Fin[_n], Int],
    r: Arr[Fin[_n], Int],
    y: Arr[Fin[_n], Real],
):
    for i in y.dom:
        y[i] = x[p[i]] + x[q[i]] + x[r[i]]


@kernel(non_polyhedral=True)
def _copy_same_index_diff_targets(
    x: Arr[Fin[_m], Real],
    p: Arr[Fin[_n], Int],
    y: Arr[Fin[_k], Real],
):
    for i in p.dom:
        y[p[i]] = x[p[i]]


@kernel(non_polyhedral=True)
def _add_scaled_offset_indirect(
    x: Arr[Fin[_m], Real],
    p: Arr[Fin[_n], Int],
    q: Arr[Fin[_n], Int],
    y: Arr[Fin[_n], Real],
):
    for i in y.dom:
        y[i] = x[p[i] + 1] + x[2 * q[i] - 1]


@kernel(non_polyhedral=True)
def _put_indirect(ix: Arr[Fin[_n], Int], y: Arr[Fin[_m], Real]):
    for i in ix.dom:
        y[ix[i]] = 1.0


@kernel
def _put_typed_fin(ix: Arr[Fin[_n], Fin[_m]], y: Arr[Fin[_m], Real]):
    for i in ix.dom:
        y[ix[i]] = 1.0


@kernel(non_polyhedral=True)
def _guarded_put(
    ix: Arr[Fin[_n], Int],
    mask: Arr[Fin[_n], Int],
    y: Arr[Fin[_m], Real],
):
    for i in ix.dom:
        if mask[i] > 0:
            y[ix[i]] = 1.0


@kernel(non_polyhedral=True)
def _loop_guarded_put(ix: Arr[Fin[_n], Int], y: Arr[Fin[_m], Real]):
    for i in ix.dom:
        if i >= 1:
            y[ix[i]] = 1.0


@kernel(non_polyhedral=True)
def _self_mod_put(ix: Arr[Fin[_n], Int], y: Arr[Fin[_m], Real]):
    for i in ix.dom:
        ix[i] = ix[i] + 1
    for i in ix.dom:
        y[ix[i]] = 1.0


@kernel(non_polyhedral=True)
def _quad_put(x: Arr[Fin[_n], Real], y: Arr[Fin[_m], Real]):
    for i in x.dom:
        y[i * i] = x[i]


@kernel
def _copy_oob(x: Arr[Fin[_n], Real], y: Arr[Fin[_m], Real]):
    for i in x.dom:
        y[i] = x[i]


@kernel
def _double_it(x: Arr[Fin[_n], Real], y: Arr[Fin[_n], Real]):
    for i in x.dom:
        y[i] = 2.0 * x[i]


@kernel
def _double_generic(x: Arr[Fin[_n], _T], y: Arr[Fin[_n], _T]):
    for i in x.dom:
        y[i] = 2 * x[i]


# ---------------------------------------------------------------------------
# #1071: Multiple indirect index arrays on the same target array
# ---------------------------------------------------------------------------


class TestMultiIndexIndirectBounds:
    def test_two_index_arrays_checked_across_all_builds(
        self, tmp_path: Path
    ) -> None:
        big = np.arange(100.0, 110.0)
        good = np.array([0, 1, 2])
        bad_hi = np.array([0, 5, 1])
        bad_neg = np.array([0, -1, 1])

        s = Schedule(_add_two_indirect)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            aot_art = s.compile("aot_native", output_dir=tmp_path / "aot_two")
            aot_lib = aot_art.load()
            aot_disk = AOTLibrary.load(aot_art.shared_lib_path)
            bundle = StageBundle({"add_two": s}).compile()
            builds = [
                ("compiled", s.compiled()),
                ("compile", s.compile()),
                ("compile_c", s.compile_c()),
                ("lir", s.compile(backend="lir")),
                ("compile_c_lir", s.compile_c(backend="lir")),
                ("optimize_lir", s.optimize_lir().compile()),
                ("optimize_lir_compiled", s.optimize_lir().compiled()),
                ("stage_bundle", bundle.add_two),
                ("aot_load", aot_lib._add_two_indirect),
                ("aot_disk", aot_disk._add_two_indirect),
            ]

        for name, fn in builds:
            # Valid call computes expected sum.
            y_ok = np.zeros(3)
            fn(x=big[:4], p=good, q=good, y=y_ok)
            np.testing.assert_allclose(y_ok, [200.0, 202.0, 204.0], err_msg=name)

            # Bad first index, bad second index, negative second index -> IndexError.
            for p_arr, q_arr in (
                (bad_hi, good),
                (good, bad_hi),
                (good, bad_neg),
                (bad_neg, good),
            ):
                y_buf = np.zeros(8)
                with pytest.raises(IndexError):
                    fn(x=big[:4], p=p_arr, q=q_arr, y=y_buf[:3])
                assert np.all(y_buf[3:] == 0.0), f"{name} wrote OOB past y[:3]"
                if name != "compiled":
                    assert np.all(y_buf == 0.0), f"{name} mutated y on IndexError"

    def test_three_index_arrays_all_checked(self) -> None:
        big = np.arange(10.0, 20.0)
        good = np.array([0, 1, 2])
        bad = np.array([0, 6, 1])

        s = Schedule(_add_three_indirect)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fns = [s.compile(), s.compile_c(), s.compile(backend="lir")]

        for fn in fns:
            y_ok = np.zeros(3)
            fn(x=big[:4], p=good, q=good, r=good, y=y_ok)
            np.testing.assert_allclose(y_ok, [30.0, 33.0, 36.0])

            for p_arr, q_arr, r_arr in (
                (bad, good, good),
                (good, bad, good),
                (good, good, bad),
            ):
                y_out = np.zeros(3)
                with pytest.raises(IndexError):
                    fn(x=big[:4], p=p_arr, q=q_arr, r=r_arr, y=y_out)
                assert np.all(y_out == 0.0)

    def test_same_index_array_into_two_differently_sized_targets(self) -> None:
        s = Schedule(_copy_same_index_diff_targets)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fns = [s.compile(), s.compile_c(), s.compile(backend="lir")]

        for fn in fns:
            # Index 5 is valid for x (len 8) but OOB for y (len 4).
            y_buf = np.zeros(12)
            with pytest.raises(IndexError):
                fn(x=np.arange(8.0), p=np.array([0, 5, 1]), y=y_buf[:4])
            assert np.all(y_buf == 0.0)

            # Index 5 is valid for y (len 8) but OOB for x (len 4).
            y_buf2 = np.zeros(12)
            with pytest.raises(IndexError):
                fn(x=np.arange(4.0), p=np.array([0, 5, 1]), y=y_buf2[:8])
            assert np.all(y_buf2 == 0.0)

            # Valid for both.
            y_ok = np.zeros(8)
            fn(x=np.arange(10.0, 18.0), p=np.array([0, 2, 3]), y=y_ok[:4])
            np.testing.assert_allclose(y_ok[:4], [10.0, 0.0, 12.0, 13.0])
            assert np.all(y_ok[4:] == 0.0)

    def test_scaled_and_offset_indirect_indices_checked(self, tmp_path: Path) -> None:
        big = np.arange(100.0, 120.0)
        s = Schedule(_add_scaled_offset_indirect)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            aot = s.compile("aot_native", output_dir=tmp_path / "aot_scaled").load()
            fns = [
                s.compile(),
                s.compile_c(),
                s.compile(backend="lir"),
                aot._add_scaled_offset_indirect,
            ]

        for fn in fns:
            # Valid: p+1 in {1,2}, 2*q-1 in {1,3} inside x[:4].
            y_ok = np.zeros(2)
            fn(x=big[:4], p=np.array([0, 1]), q=np.array([1, 2]), y=y_ok)
            np.testing.assert_allclose(y_ok, [202.0, 205.0])

            # Bad q: 2*0 - 1 = -1 -> IndexError.
            y_bad1 = np.zeros(2)
            with pytest.raises(IndexError):
                fn(x=big[:4], p=np.array([0, 1]), q=np.array([0, 1]), y=y_bad1)
            assert np.all(y_bad1 == 0.0)

            # Bad q: 2*3 - 1 = 5 >= 4 -> IndexError.
            y_bad2 = np.zeros(2)
            with pytest.raises(IndexError):
                fn(x=big[:4], p=np.array([0, 1]), q=np.array([1, 3]), y=y_bad2)
            assert np.all(y_bad2 == 0.0)

    def test_disk_cached_compile_c_and_bind_check_second_index(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("LOOPTY_CACHE_DIR", str(tmp_path))
        monkeypatch.delenv("LOOPTY_NO_DISK_CACHE", raising=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _add_two_indirect.compile_c()
            loaded = _add_two_indirect.compile_c()
        assert loaded.startup.startswith("loaded")

        big = np.arange(100.0, 110.0)
        p = np.array([0, 1, 2])
        q = np.array([0, 1, 2])
        y = np.zeros(3)
        bound = loaded.bind(x=big[:4], p=p, q=q, y=y)
        bound()
        np.testing.assert_allclose(y, [200.0, 202.0, 204.0])

        # Mutate second index array in place -> bound() must catch OOB.
        q[1] = 7
        with pytest.raises(IndexError):
            bound()


# ---------------------------------------------------------------------------
# #1072: AOT native library runtime index checks & .assume(...) enforcement
# ---------------------------------------------------------------------------


class TestAOTLibraryRuntimeSoundness:
    def test_aot_library_refuses_bad_indirect_index_zero_oob_write(
        self, tmp_path: Path
    ) -> None:
        s = Schedule(_put_indirect)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            art = s.compile("aot_native", output_dir=tmp_path / "aot_put")

        # 1. artifact.load(), 2. AOTLibrary.load(so), 3. embedded manifest only.
        lib_art = art.load()
        lib_disk = AOTLibrary.load(art.shared_lib_path)
        art.manifest_path.unlink()
        lib_embedded = AOTLibrary.load(art.shared_lib_path)

        for lib in (lib_art, lib_disk, lib_embedded):
            big = np.zeros(12)
            with pytest.raises(IndexError):
                lib._put_indirect(ix=np.array([0, 6, 1]), y=big[:4])
            assert np.all(big == 0.0)

            # Negative index into interior slice must not touch prefix.
            big_neg = np.zeros(12)
            with pytest.raises(IndexError):
                lib._put_indirect(ix=np.array([0, -1, 1]), y=big_neg[2:6])
            assert np.all(big_neg == 0.0)

            # Valid call writes only inside the slice.
            big_ok = np.zeros(12)
            lib._put_indirect(ix=np.array([0, 3, 1]), y=big_ok[:4])
            np.testing.assert_allclose(big_ok[:4], [1.0, 1.0, 0.0, 1.0])
            assert np.all(big_ok[4:] == 0.0)

    def test_aot_library_enforces_assume_size_conditions_zero_oob_write(
        self, tmp_path: Path
    ) -> None:
        s = Schedule(_copy_oob).assume(_copy_oob.n <= _copy_oob.m)
        art = s.compile("aot_native", output_dir=tmp_path / "aot_assume")

        lib_art = art.load()
        lib_disk = AOTLibrary.load(art.shared_lib_path)
        art.manifest_path.unlink()
        lib_embedded = AOTLibrary.load(art.shared_lib_path)

        for lib in (lib_art, lib_disk, lib_embedded):
            big = np.zeros(12)
            with pytest.raises(ValueError, match="n <= m"):
                lib._copy_oob(x=np.ones(6), y=big[:3])
            assert np.all(big == 0.0)

            big_ok = np.zeros(12)
            lib._copy_oob(x=np.ones(3), y=big_ok[:5])
            np.testing.assert_allclose(big_ok[:3], 1.0)
            assert np.all(big_ok[3:] == 0.0)

    def test_aot_library_enforces_typed_fin_index_values(
        self, tmp_path: Path
    ) -> None:
        s = Schedule(_put_typed_fin)
        art = build_library([s], tmp_path / "aot_fin", name="fin_lib")
        lib = AOTLibrary.load(art.shared_lib_path)

        big = np.zeros(12)
        with pytest.raises(IndexError):
            lib._put_typed_fin(ix=np.array([0, 7, 1], dtype=np.int32), y=big[:4])
        assert np.all(big == 0.0)

        big_ok = np.zeros(12)
        lib._put_typed_fin(ix=np.array([0, 2, 1], dtype=np.int32), y=big_ok[:4])
        np.testing.assert_allclose(big_ok[:4], [1.0, 1.0, 1.0, 0.0])
        assert np.all(big_ok[4:] == 0.0)

    def test_aot_library_enforces_guarded_and_non_affine_concrete_bounds(
        self, tmp_path: Path
    ) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            art_g = Schedule(_guarded_put).compile(
                "aot_native", output_dir=tmp_path / "aot_guarded"
            )
            art_q = Schedule(_quad_put).compile(
                "aot_native", output_dir=tmp_path / "aot_quad"
            )

        for lib_g in (art_g.load(), AOTLibrary.load(art_g.shared_lib_path)):
            # Masked sentinel passes without writing outside slice.
            y_ok = np.zeros(12)
            lib_g._guarded_put(
                ix=np.array([0, 99, 2]),
                mask=np.array([1, 0, 1]),
                y=y_ok[:4],
            )
            np.testing.assert_allclose(y_ok[:4], [1.0, 0.0, 1.0, 0.0])
            assert np.all(y_ok[4:] == 0.0)

            # Unmasked OOB raises IndexError with zero bytes written.
            y_bad = np.zeros(12)
            with pytest.raises(IndexError):
                lib_g._guarded_put(
                    ix=np.array([0, 7, 2]),
                    mask=np.array([1, 1, 1]),
                    y=y_bad[:4],
                )
            assert np.all(y_bad == 0.0)

        for lib_q in (art_q.load(), AOTLibrary.load(art_q.shared_lib_path)):
            y_bad = np.zeros(12)
            with pytest.raises(IndexError):
                lib_q._quad_put(x=np.ones(3), y=y_bad[:4])  # i=2 -> 4 >= 4
            assert np.all(y_bad == 0.0)

            y_ok = np.zeros(12)
            lib_q._quad_put(x=np.array([1.0, 2.0, 3.0]), y=y_ok[:5])
            np.testing.assert_allclose(y_ok[:5], [1.0, 2.0, 0.0, 0.0, 3.0])
            assert np.all(y_ok[5:] == 0.0)

    def test_aot_strict_soundness_refuses_undecided_indirect_index(
        self, tmp_path: Path
    ) -> None:
        with pytest.raises(UndecidedBuild):
            Schedule(_put_indirect).compile(
                "aot_native",
                strict_soundness=True,
                output_dir=tmp_path / "aot_strict_refused",
            )

    def test_aot_library_guarded_and_non_affine_checks_work_across_processes(
        self, tmp_path: Path
    ) -> None:
        """Copied .so enforces guarded/non-affine bounds in fresh processes."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            art_i = Schedule(_loop_guarded_put).compile(
                "aot_native", output_dir=tmp_path / "aot_i_guard"
            )
            art_m = Schedule(_guarded_put).compile(
                "aot_native", output_dir=tmp_path / "aot_mask_guard"
            )
            art_q = Schedule(_quad_put).compile(
                "aot_native", output_dir=tmp_path / "aot_quad_xproc"
            )
            art_sm = Schedule(_self_mod_put).compile(
                "aot_native", output_dir=tmp_path / "aot_self_mod"
            )

        # Copy standalone .so files WITHOUT manifest.json to a fresh directory.
        ship_dir = tmp_path / "shipped"
        ship_dir.mkdir()
        so_i = ship_dir / art_i.shared_lib_path.name
        so_m = ship_dir / art_m.shared_lib_path.name
        so_q = ship_dir / art_q.shared_lib_path.name
        so_sm = ship_dir / art_sm.shared_lib_path.name
        shutil.copy2(art_i.shared_lib_path, so_i)
        shutil.copy2(art_m.shared_lib_path, so_m)
        shutil.copy2(art_q.shared_lib_path, so_q)
        shutil.copy2(art_sm.shared_lib_path, so_sm)

        script = """
import sys
import numpy as np
from loopty.backends.aot import AOTLibrary

so_i, so_m, so_q, so_sm = sys.argv[1:5]

# 1. Loop-guarded indirect write (if i >= 1: y[ix[i]] = 1.0)
lib_i = AOTLibrary.load(so_i)
y_ok = np.zeros(8)
lib_i._loop_guarded_put(ix=np.array([99, 3, 1]), y=y_ok[:4])
np.testing.assert_allclose(y_ok[:4], [0.0, 1.0, 0.0, 1.0])
assert np.all(y_ok[4:] == 0.0)

y_bad = np.zeros(8)
try:
    lib_i._loop_guarded_put(ix=np.array([0, 6, 1]), y=y_bad[:4])
except IndexError:
    pass
else:
    raise AssertionError("Expected IndexError for taken-branch OOB")
assert np.all(y_bad == 0.0)

# 2. Data-masked indirect write (if mask[i] > 0: y[ix[i]] = 1.0)
lib_m = AOTLibrary.load(so_m)
ym_ok = np.zeros(8)
lib_m._guarded_put(ix=np.array([0, 99, 2]), mask=np.array([1, 0, 1]), y=ym_ok[:4])
np.testing.assert_allclose(ym_ok[:4], [1.0, 0.0, 1.0, 0.0])
assert np.all(ym_ok[4:] == 0.0)

ym_bad = np.zeros(8)
try:
    lib_m._guarded_put(ix=np.array([0, 6, 2]), mask=np.array([1, 1, 1]), y=ym_bad[:4])
except IndexError:
    pass
else:
    raise AssertionError("Expected IndexError for unmasked OOB")
assert np.all(ym_bad == 0.0)

# 3. Non-affine quadratic write (y[i * i] = x[i])
lib_q = AOTLibrary.load(so_q)
yq_ok = np.zeros(8)
lib_q._quad_put(x=np.array([1.0, 2.0, 3.0]), y=yq_ok[:5])
np.testing.assert_allclose(yq_ok[:5], [1.0, 2.0, 0.0, 0.0, 3.0])
assert np.all(yq_ok[5:] == 0.0)

yq_bad = np.zeros(8)
try:
    lib_q._quad_put(x=np.ones(3), y=yq_bad[:4])
except IndexError:
    pass
else:
    raise AssertionError("Expected IndexError for non-affine OOB")
assert np.all(yq_bad == 0.0)

# 4. Self-modifying index array must not mutate ix or y on OOB
lib_sm = AOTLibrary.load(so_sm)
ix_bad = np.array([0, 3, 1])
y_sm_bad = np.zeros(8)
try:
    lib_sm._self_mod_put(ix=ix_bad, y=y_sm_bad[:4])  # 3 + 1 == 4 >= 4
except IndexError:
    pass
else:
    raise AssertionError("Expected IndexError for self-modified index OOB")
np.testing.assert_array_equal(ix_bad, [0, 3, 1])
assert np.all(y_sm_bad == 0.0)

ix_ok = np.array([0, 2, 1])
y_sm_ok = np.zeros(8)
lib_sm._self_mod_put(ix=ix_ok, y=y_sm_ok[:4])
np.testing.assert_array_equal(ix_ok, [1, 3, 2])
np.testing.assert_allclose(y_sm_ok[:4], [0.0, 1.0, 1.0, 1.0])
assert np.all(y_sm_ok[4:] == 0.0)
print("CROSS_PROCESS_OK")
"""
        proc = subprocess.run(
            [sys.executable, "-c", script, str(so_i), str(so_m), str(so_q), str(so_sm)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        assert "CROSS_PROCESS_OK" in proc.stdout


# ---------------------------------------------------------------------------
# #1073: optimize_lir().with_ftz() & LIR-backed schedule origin preservation
# ---------------------------------------------------------------------------


class TestLIRScheduleOriginPreservation:
    @pytest.mark.parametrize("ftz_mode", ["on", "auto", "off"])
    def test_optimize_lir_with_ftz_preserves_soundness_refusal(
        self, ftz_mode: str, tmp_path: Path
    ) -> None:
        s_opt = Schedule(_copy_oob).optimize_lir()
        s_ftz = s_opt.with_ftz(ftz_mode)

        assert s_ftz._origin_schedule is not None
        assert any(f.status.value == "refuted" for f in basis_of(s_ftz).open)

        for strict_flag in (True, None):
            big = np.zeros(8)
            with pytest.raises((UndecidedBuild, ValueError)):
                s_ftz.compile(strict_soundness=strict_flag)(
                    x=np.ones(6), y=big[:3]
                )
            assert np.all(big == 0.0)

        with pytest.raises((UndecidedBuild, ValueError)):
            s_ftz.compiled(strict_soundness=True)

        with pytest.raises((UndecidedBuild, ValueError)):
            s_ftz.compile(
                "aot_native",
                strict_soundness=True,
                output_dir=tmp_path / f"ftz_{ftz_mode}",
            )

    def test_optimize_lir_compiled_and_retarget_preserve_origin(self) -> None:
        s_opt = Schedule(_copy_oob).optimize_lir()
        with pytest.raises((UndecidedBuild, ValueError)):
            s_opt.compiled()
        with pytest.raises((UndecidedBuild, ValueError)):
            s_opt.compiled(strict_soundness=True)

        s_ret = s_opt.retarget("c")
        assert s_ret._origin_schedule is not None
        with pytest.raises((UndecidedBuild, ValueError)):
            s_ret.compile(strict_soundness=True)

    def test_optimize_lir_with_ftz_preserves_assume_and_waivers(self) -> None:
        # 1. assume() before optimize_lir().with_ftz() enforces n <= m at runtime.
        s_ass = Schedule(_copy_oob).assume(_copy_oob.n <= _copy_oob.m)
        s_chain = s_ass.optimize_lir().with_ftz("on")
        assert s_chain.ftz_enabled is True
        assert s_chain.assumptions == s_ass.assumptions

        fn = s_chain.compile(strict_soundness=True)
        big_bad = np.zeros(8)
        with pytest.raises(ValueError):
            fn(x=np.ones(6), y=big_bad[:3])
        assert np.all(big_bad == 0.0)

        big_ok = np.zeros(8)
        fn(x=np.ones(3), y=big_ok[:5])
        np.testing.assert_allclose(big_ok[:3], 1.0)
        assert np.all(big_ok[3:] == 0.0)

        # 2. assume() AFTER optimize_lir() also works and is enforced.
        s_after = Schedule(_copy_oob).optimize_lir().assume(_copy_oob.n <= _copy_oob.m)
        fn_after = s_after.with_ftz("on").compile(strict_soundness=True)
        big_bad2 = np.zeros(8)
        with pytest.raises(ValueError):
            fn_after(x=np.ones(6), y=big_bad2[:3])
        assert np.all(big_bad2 == 0.0)

        # 3. Waivers on undecided facts survive optimize_lir().with_ftz().
        s_put = Schedule(_put_indirect)
        open_fact = basis_of(s_put).open[0]
        s_waived = s_put.waive(open_fact.id, reason="caller bounds ix")
        s_waived_ftz = s_waived.optimize_lir().with_ftz("on")
        assert open_fact.id in s_waived_ftz.waivers
        assert not basis_of(s_waived_ftz).open
        fn_w = s_waived_ftz.compile(strict_soundness=True)
        y_w = np.zeros(4)
        fn_w(ix=np.array([0, 2, 1]), y=y_w)
        np.testing.assert_allclose(y_w, [1.0, 1.0, 1.0, 0.0])

    def test_with_ftz_before_optimize_lir_preserves_both_ftz_and_origin(self) -> None:
        s_oob = Schedule(_copy_oob).with_ftz("on").optimize_lir()
        assert s_oob.ftz_enabled is True
        assert s_oob._origin_schedule is not None
        with pytest.raises((UndecidedBuild, ValueError)):
            s_oob.compile(strict_soundness=True)

        s_ok = Schedule(_double_it).with_ftz("on").optimize_lir()
        assert s_ok.ftz_enabled is True
        fn = s_ok.compile(openmp=False)
        assert "fp_relaxed" in fn.evidence
        y = np.zeros(4)
        fn(x=np.array([1.0, 2.0, 3.0, 4.0]), y=y)
        np.testing.assert_allclose(y, [2.0, 4.0, 6.0, 8.0])


# ---------------------------------------------------------------------------
# Compile keyword validation & generic fallback option-drop refusal
# ---------------------------------------------------------------------------


class TestCompileKwargAndFallbackValidation:
    def test_misspelled_compile_kwargs_raise_type_error(self) -> None:
        with pytest.raises(TypeError, match="certfy.*certify"):
            Schedule(_double_it).compile(certfy=True)

        with pytest.raises(TypeError, match="certfy.*certify"):
            Schedule(_double_generic).compile(certfy=True)

        with pytest.raises(TypeError, match="verify_readbck.*verify_readback"):
            Schedule(_double_it).compile(backend="lir", verify_readbck="strict")

        with pytest.raises(TypeError, match="certfy.*certify"):
            Schedule(_double_it).optimize_lir().compile(certfy=True)

        with pytest.raises(TypeError, match="certfy"):
            Schedule(_double_it).compile(preset="cpu_fast", certfy=True)

    def test_generic_compile_refuses_silently_dropped_options(self) -> None:
        # Default call and benign off-switches satisfied by compiled() succeed.
        x = np.array([1.0, 2.0, 3.0], dtype=np.float64)
        for kw in (
            {},
            {"openmp": False},
            {"native": False},
            {"cache": False},
            {"opt_level": 3},
            {"openmp": False, "native": False, "cache": False},
        ):
            fn_generic = Schedule(_double_generic).compile(**kw)
            y = np.zeros(3, dtype=np.float64)
            fn_generic(x=x, y=y)
            np.testing.assert_allclose(y, [2.0, 4.0, 6.0], err_msg=str(kw))

        # Explicitly passed options that PolymorphicCompiled drops must raise.
        with pytest.raises(ValueError, match="openmp=True"):
            Schedule(_double_generic).compile(openmp=True)

        with pytest.raises(ValueError, match="minimum_proof='Lean-proved'"):
            Schedule(_double_generic).compile(minimum_proof="Lean-proved")

        with pytest.raises(ValueError, match="opt_level=0"):
            Schedule(_double_generic).compile(opt_level=0)

        with pytest.raises(ValueError, match="verify_readback"):
            Schedule(_double_generic).compile(verify_readback=True)

        with pytest.raises(ValueError, match="verify_readback"):
            Schedule(_double_generic).compile(verify_readback="strict")

        with pytest.raises(ValueError, match="certify=True"):
            Schedule(_double_generic).compile(certify=True)

        with pytest.raises(ValueError, match="extra_flags"):
            Schedule(_double_generic).compile(extra_flags=("-O2",))

        with pytest.raises(ValueError, match="explicit_cc"):
            Schedule(_double_generic).compile(explicit_cc="gcc")
