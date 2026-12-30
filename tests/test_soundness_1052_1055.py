# SPDX-License-Identifier: MIT
"""Regression tests for OOB-write soundness issues #1052, #1053, #1054, #1055.

Covers:
1. #1052: ``compile()`` and ``compile_c()`` (plus ``backend='lir'``,
   ``optimize_lir().compile()``, ``bind()``, negative/guarded/non-affine
   indices) must check undecidable/indirect index values at runtime instead of
   writing past slice bounds.
2. #1053: ``compile_c()`` (both ``loopy`` and ``lir`` backends, strided and
   contiguous) must refuse refuted bounds unconditionally rather than warning
   and writing out of bounds.
3. #1054: After ``optimize_lir()`` or any other lowered-code step, ``compile()``
   and ``compile('aot_native')`` must preserve refuted-fact refusal,
   ``strict_soundness``, ``verify_readback='strict'``, ``certify=True``,
   ``backend`` validation, waivers, and ``assume(...)`` runtime checks.
4. #1055: ``Schedule.waive()`` and ambient ``with waive(...):`` must never
   accept a ``REFUTED`` fact (waivers only accept undecided facts).
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest

from loopty import Arr, Fin, Int, Real, Schedule, dims, kernel
from loopty.verify.decided import UndecidedBuild, basis_of, waive

_n, _m = dims("n m")


@kernel(non_polyhedral=True)
def _scatter(
    x: Arr[Fin[_n], Real],
    idx: Arr[Fin[_n], Int],
    y: Arr[Fin[_m], Real],
):
    for i in x.dom:
        y[idx[i]] += x[i]


@kernel(non_polyhedral=True)
def _guarded_scatter(
    x: Arr[Fin[_n], Real],
    idx: Arr[Fin[_n], Int],
    mask: Arr[Fin[_n], Int],
    y: Arr[Fin[_m], Real],
):
    for i in x.dom:
        if mask[i] > 0:
            y[idx[i]] += x[i]


@kernel(non_polyhedral=True)
def _scatter_quad(
    x: Arr[Fin[_n], Real],
    y: Arr[Fin[_m], Real],
):
    for i in x.dom:
        y[i * i] = x[i]


@kernel
def _scatter_scalar(
    x: Arr[Fin[_n], Real],
    k: Int,
    y: Arr[Fin[_m], Real],
):
    for i in x.dom:
        y[k] += x[i]


@kernel
def _copy_oob(x: Arr[Fin[_n], Real], y: Arr[Fin[_m], Real]):
    for i in x.dom:
        y[i] = x[i]


@kernel
def _double_it(x: Arr[Fin[_n], Real], y: Arr[Fin[_n], Real]):
    for i in x.dom:
        y[i] = 2 * x[i]


# ---------------------------------------------------------------------------
# #1055: Schedule.waive() and ambient waive() must NEVER accept REFUTED facts
# ---------------------------------------------------------------------------


class TestWaiveRefusesRefuted1055:
    def test_schedule_waive_refuses_refuted_fact(self) -> None:
        s = Schedule(_copy_oob)
        open_facts = basis_of(s).open
        assert open_facts
        refuted = [f for f in open_facts if f.status.value == "refuted"]
        assert refuted

        for fact in refuted:
            with pytest.raises(ValueError, match="cannot waive a refuted fact"):
                s.waive(fact.id, reason="a test")

        # Same after optimize_lir().
        s_opt = s.optimize_lir()
        for fact in refuted:
            with pytest.raises(ValueError, match="cannot waive a refuted fact"):
                s_opt.waive(fact.id, reason="a test")

    def test_ambient_waive_cannot_waive_refuted_fact(self) -> None:
        s = Schedule(_copy_oob)
        fact = next(f for f in basis_of(s).open if f.status.value == "refuted")

        with waive(fact.id, reason="ambient attempt"):
            b = basis_of(s)
            assert any(f.id == fact.id for f in b.open)
            assert not any(wf.id == fact.id for wf, _ in b.waived)

            for name in ("compiled", "compile_c", "compile"):
                y_full = np.zeros(8)
                with pytest.raises((ValueError, IndexError)):
                    getattr(s, name)(strict_soundness=True)(
                        x=np.ones(6), y=y_full[:3]
                    )
                assert np.all(y_full[3:] == 0.0)

    def test_waive_still_accepts_undecided_fact(self) -> None:
        s = Schedule(_scatter)
        undecided = [f for f in basis_of(s).open if f.status.value != "refuted"]
        assert undecided
        s_waived = s.waive(undecided[0].id, reason="caller ensures idx < m")
        assert not basis_of(s_waived).open
        fn = s_waived.compile(strict_soundness=True)
        y_full = np.zeros(8)
        fn(x=np.ones(3), idx=np.array([0, 1, 2]), y=y_full[:4])
        np.testing.assert_allclose(y_full[:4], [1.0, 1.0, 1.0, 0.0])
        assert np.all(y_full[4:] == 0.0)


# ---------------------------------------------------------------------------
# #1053: compile_c() must refuse refuted bounds unconditionally
# ---------------------------------------------------------------------------


class TestCompileCRefusesRefuted1053:
    def test_compile_c_refuses_refuted_bounds_without_oob_write(self) -> None:
        for name in ("compile", "compiled", "compile_c"):
            y_full = np.zeros(8)
            with pytest.raises((ValueError, IndexError)):
                getattr(Schedule(_copy_oob), name)()(x=np.ones(6), y=y_full[:3])
            assert np.all(y_full[3:] == 0.0)

    @pytest.mark.parametrize("backend", ["loopy", "lir"])
    def test_compile_c_refuses_refuted_for_both_backends(self, backend: str) -> None:
        with pytest.raises(ValueError, match="out-of-bounds|Refused"):
            Schedule(_copy_oob).compile_c(backend=backend)

    def test_compile_c_refuses_refuted_when_strided(self) -> None:
        with pytest.raises(ValueError, match="out-of-bounds|Refused"):
            Schedule(_copy_oob).compile_c(strided=True)

    def test_compile_c_allows_assumed_bounds_and_enforces_at_call(self) -> None:
        s_ok = Schedule(_copy_oob).assume(_copy_oob.n <= _copy_oob.m)
        fn = s_ok.compile_c()

        # Valid call succeeds.
        y_ok = np.zeros(8)
        fn(x=np.ones(3), y=y_ok[:5])
        np.testing.assert_allclose(y_ok[:3], 1.0)
        assert np.all(y_ok[3:] == 0.0)

        # Violating assumption raises ValueError without corrupting memory.
        y_bad = np.zeros(8)
        with pytest.raises(ValueError):
            fn(x=np.ones(6), y=y_bad[:3])
        assert np.all(y_bad == 0.0)


# ---------------------------------------------------------------------------
# #1054: After optimize_lir() (or any LIR step), compile() preserves full gates
# ---------------------------------------------------------------------------


class TestLoweredSchedulePreservesSoundness1054:
    def test_optimize_lir_refuses_refuted_in_strict_and_default_modes(self) -> None:
        for strict_flag in (True, None):
            for s in (Schedule(_copy_oob), Schedule(_copy_oob).optimize_lir()):
                y_full = np.zeros(8)
                with pytest.raises((ValueError, IndexError)):
                    s.compile(strict_soundness=strict_flag)(
                        x=np.ones(6), y=y_full[:3]
                    )
                assert np.all(y_full == 0.0)

    def test_optimize_lir_preserves_readback_and_certify_evidence(self) -> None:
        f_plain = Schedule(_double_it).compile(
            verify_readback="strict", certify=True, openmp=False
        )
        f_opt = Schedule(_double_it).optimize_lir().compile(
            verify_readback="strict", certify=True, openmp=False
        )
        assert "ISL-decided" in f_plain.evidence
        assert "readback-checked" in f_plain.evidence
        assert "ISL-decided" in f_opt.evidence
        assert "readback-checked" in f_opt.evidence
        assert f_opt.readback_report is not None
        assert f_opt.readback_report.verdict == "accepted"

        x = np.array([1.0, 2.0, 3.0])
        y = np.zeros(3)
        f_opt(x=x, y=y)
        np.testing.assert_allclose(y, [2.0, 4.0, 6.0])

    def test_optimize_lir_rejects_invalid_backend(self) -> None:
        with pytest.raises(ValueError, match="nonsense"):
            Schedule(_double_it).optimize_lir().compile(backend="nonsense")

    def test_optimize_lir_aot_native_refuses_refuted(self, tmp_path: Path) -> None:
        with pytest.raises((ValueError, UndecidedBuild)):
            Schedule(_copy_oob).optimize_lir().compile(
                "aot_native",
                strict_soundness=True,
                output_dir=tmp_path / "aot_refused",
            )
        with pytest.raises(ValueError):
            Schedule(_copy_oob).optimize_lir().compile(
                "aot_native",
                output_dir=tmp_path / "aot_refused_default",
            )

    def test_optimize_lir_preserves_assume_size_conditions_at_runtime(self) -> None:
        s_ass = Schedule(_copy_oob).assume(_copy_oob.n <= _copy_oob.m)
        for fn in (
            s_ass.compile(backend="lir"),
            s_ass.optimize_lir().compile(),
        ):
            y_bad = np.zeros(8)
            with pytest.raises(ValueError):
                fn(x=np.ones(6), y=y_bad[:3])
            assert np.all(y_bad == 0.0)

            y_ok = np.zeros(8)
            fn(x=np.ones(3), y=y_ok[:5])
            np.testing.assert_allclose(y_ok[:3], 1.0)
            assert np.all(y_ok[3:] == 0.0)


# ---------------------------------------------------------------------------
# #1052: compile() and compile_c() check undecided / indirect index values
# ---------------------------------------------------------------------------


class TestIndirectBoundsChecked1052:
    @pytest.mark.parametrize("method", ["compiled", "compile_c", "compile"])
    def test_reproducer_scatter_refuses_oob_and_zero_corruption(
        self, method: str
    ) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fn = getattr(Schedule(_scatter), method)()
        y_full = np.zeros(12)
        with pytest.raises(IndexError):
            fn(x=np.ones(3), idx=np.array([0, 5, 7]), y=y_full[:4])
        assert np.all(y_full[4:] == 0.0)

    def test_scatter_checked_on_lir_and_repeat_layout_hit_calls(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fns = [
                Schedule(_scatter).compile(),
                Schedule(_scatter).compile(backend="lir"),
                Schedule(_scatter).compile_c(),
                Schedule(_scatter).compile_c(backend="lir"),
                Schedule(_scatter).optimize_lir().compile(),
            ]
        for fn in fns:
            # First call valid -> warms layout table.
            y_ok = np.zeros(12)
            fn(x=np.ones(3), idx=np.array([0, 1, 2]), y=y_ok[:4])
            np.testing.assert_allclose(y_ok[:4], [1.0, 1.0, 1.0, 0.0])
            assert np.all(y_ok[4:] == 0.0)

            # Second call with same shapes (layout HIT) and OOB positive index.
            y_hi = np.zeros(12)
            with pytest.raises(IndexError):
                fn(x=np.ones(3), idx=np.array([0, 5, 7]), y=y_hi[:4])
            assert np.all(y_hi == 0.0)

            # Negative index into interior slice must NOT corrupt prefix!
            y_neg = np.zeros(12)
            with pytest.raises(IndexError):
                fn(x=np.ones(3), idx=np.array([0, -1, 2]), y=y_neg[2:6])
            assert np.all(y_neg == 0.0)

    def test_scatter_bound_calls_recheck_mutated_indices(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for fn in (Schedule(_scatter).compile(), Schedule(_scatter).compile_c()):
                x = np.ones(3)
                idx = np.array([0, 1, 2])
                y_full = np.zeros(12)
                bound = fn.bind(x=x, idx=idx, y=y_full[:4])
                bound()
                np.testing.assert_allclose(y_full[:4], [1.0, 1.0, 1.0, 0.0])

                # Mutate idx in place to OOB -> bound() must refuse!
                idx[1] = 6
                with pytest.raises(IndexError):
                    bound()
                assert np.all(y_full[4:] == 0.0)

    def test_guarded_indirect_scatter_allows_masked_sentinel_refuses_active_oob(
        self,
    ) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fns = [
                Schedule(_guarded_scatter).compile(),
                Schedule(_guarded_scatter).compile_c(),
                Schedule(_guarded_scatter).compile(backend="lir"),
            ]
        for fn in fns:
            y_ok = np.zeros(12)
            fn(
                x=np.ones(3),
                idx=np.array([0, 99, 2]),
                mask=np.array([1, 0, 1]),
                y=y_ok[:4],
            )
            np.testing.assert_allclose(y_ok[:4], [1.0, 0.0, 1.0, 0.0])
            assert np.all(y_ok[4:] == 0.0)

            y_bad = np.zeros(12)
            with pytest.raises(IndexError):
                fn(
                    x=np.ones(3),
                    idx=np.array([0, 7, 2]),
                    mask=np.array([1, 1, 1]),
                    y=y_bad[:4],
                )
            assert np.all(y_bad == 0.0)

    def test_scalar_refuted_and_non_affine_quad_index_refuse_oob(self) -> None:
        # Affine scalar Int index is refuted at compile time on compile & compile_c.
        for method in ("compile", "compile_c"):
            with pytest.raises(ValueError, match="out-of-bounds|Refused"):
                getattr(Schedule(_scatter_scalar), method)()

        # Non-affine polynomial index y[i * i] is undecided -> checked at runtime!
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for fn in (
                Schedule(_scatter_quad).compile(),
                Schedule(_scatter_quad).compile_c(),
                Schedule(_scatter_quad).compile(backend="lir"),
            ):
                y_bad = np.zeros(12)
                with pytest.raises(IndexError):
                    fn(x=np.ones(3), y=y_bad[:4])  # i=2 -> index 4 >= 4
                assert np.all(y_bad == 0.0)

                y_ok = np.zeros(12)
                fn(x=np.array([1.0, 2.0, 3.0]), y=y_ok[:5])
                np.testing.assert_allclose(y_ok[:5], [1.0, 2.0, 0.0, 0.0, 3.0])
                assert np.all(y_ok[5:] == 0.0)

    def test_stage_bundle_refuses_refuted_and_checks_indirect_bounds(self) -> None:
        from loopty import StageBundle

        with pytest.raises(ValueError, match="out-of-bounds|Refused"):
            StageBundle({"copy": Schedule(_copy_oob)}).compile()
        with pytest.raises(ValueError, match="out-of-bounds|Refused"):
            StageBundle({"copy": Schedule(_copy_oob).optimize_lir()}).compile()

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            bundle = StageBundle({"scatter": Schedule(_scatter)}).compile()
        y_bad = np.zeros(12)
        with pytest.raises(IndexError):
            bundle.scatter(x=np.ones(3), idx=np.array([0, 5, 7]), y=y_bad[:4])
        assert np.all(y_bad == 0.0)

        y_ok = np.zeros(12)
        bundle.scatter(x=np.ones(3), idx=np.array([0, 1, 2]), y=y_ok[:4])
        np.testing.assert_allclose(y_ok[:4], [1.0, 1.0, 1.0, 0.0])
        assert np.all(y_ok[4:] == 0.0)

    def test_disk_cached_compile_c_preserves_indirect_bounds_check(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("LOOPTY_CACHE_DIR", str(tmp_path))
        monkeypatch.delenv("LOOPTY_NO_DISK_CACHE", raising=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            built = _scatter.compile_c()
            loaded = _scatter.compile_c()
        assert built.basis is not None
        assert loaded.startup.startswith("loaded")

        y_bad = np.zeros(12)
        with pytest.raises(IndexError):
            loaded(x=np.ones(3), idx=np.array([0, 5, 7]), y=y_bad[:4])
        assert np.all(y_bad == 0.0)
