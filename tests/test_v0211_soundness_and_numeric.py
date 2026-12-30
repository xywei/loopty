# SPDX-License-Identifier: MIT
"""Regression tests for v0.21.1 soundness, numeric, MPI, and bounds-check fixes.

Covers:
1. ``abs`` & ``rshift``/``lshift`` across signed/unsigned integer widths
   (``int8``..``int64``, ``uint8``..``uint64``, shifts ``0..63``) in LIR and AOT.
2. Sealing non-injective compound-expression ``DisjointWriteContract`` claims
   (``2*i + p(i) % 2 != 2*j + p(j) % 2`` and ``i + 0*p(i) != j + 0*p(j)``)
   across contract construction, ``parallelize_disjoint``, ``schedule_dynamic``,
   ``compile``, and AOT.
3. ``distribute_mpi`` output initialization (``y[i] += x[i]``), untouched-element
   preservation for partial ``reduce_op="sum"`` outputs in both
   ``run_global_loopback`` and ``DistributedMPISchedule.run()``, and automatic
   non-distributed input inference without requiring ``distributed_inputs``.
4. LIR / AOT numeric & bounds-check semantics: float floored ``%``, float ``//``,
   narrow unsigned wraparound (``uint8``/``uint16``), strict L3 readback on
   integer ``x[i] + z[i]``, ``IndexError`` naming offending array and index for
   plain & guarded index arrays, and freestanding ``*_loopty_bounds_check`` C
   export for plain indirect indexing ``y[ix[i]]``.
"""
# ruff: noqa: F821 - symbolic kernel dimensions

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import lanky
import numpy as np
import pytest
from lanky.ir import Add, Comparison, Forall, Product, Remainder, Subscript, Var
from lanky.ledger import Fact, Status
from lanky.prelude import Int as LInt

from loopty import (
    Arr,
    DisjointWriteContract,
    Fin,
    Real,
    Schedule,
    dims,
    kernel,
    reduce_max,
    reduce_min,
    reduce_sum,
)
from loopty.backends.aot import AOTLibrary, build_library
from loopty.backends.c_cache import compile_lir_c_cached
from loopty.ir.lir_schedule import LIRTransformError
from loopty.math import cast, clz, lshift, popcount, rint, rshift
from loopty.pipeline.mpi.comm import LoopbackMPIComm

_n, _m = dims("n m")


# ---------------------------------------------------------------------------
# 1. Integer abs() and rshift()/lshift() across all widths (LIR + AOT)
# ---------------------------------------------------------------------------


class TestLIRIntegerAbsAndShifts:
    """``abs`` and bit-shifts must match NumPy/plain compile across all widths."""

    @pytest.mark.parametrize(
        "dt",
        [
            np.int8,
            np.int16,
            np.int32,
            np.int64,
            np.uint8,
            np.uint16,
            np.uint32,
            np.uint64,
        ],
    )
    def test_abs_all_integer_widths_lir_and_optimize_lir(self, dt: type) -> None:
        @kernel
        def k_abs(x: Arr[Fin[_n], dt], y: Arr[Fin[_n], dt]):
            for i in y.dom:
                y[i] = abs(x[i])

        if np.issubdtype(dt, np.signedinteger):
            vals = [7, -7, 0, np.iinfo(dt).min, np.iinfo(dt).max, -1, 1]
        else:
            vals = [7, 200, 0, np.iinfo(dt).max, 1]
        x = np.array(vals, dtype=dt)
        y_plain = np.zeros_like(x)
        y_lir = np.zeros_like(x)
        y_opt = np.zeros_like(x)
        k_abs.compile()(x, y_plain)
        k_abs.compile(backend="lir")(x, y_lir)
        Schedule(k_abs).optimize_lir().compile()(x, y_opt)
        np.testing.assert_array_equal(y_lir, y_plain)
        np.testing.assert_array_equal(y_opt, y_plain)

    def test_abs_and_rshift_int64_aot(self, tmp_path: Path) -> None:
        @kernel
        def k_abs64(x: Arr[Fin[_n], np.int64], y: Arr[Fin[_n], np.int64]):
            for i in y.dom:
                y[i] = abs(x[i])

        @kernel
        def k_rshift63(x: Arr[Fin[_n], np.int64], y: Arr[Fin[_n], np.int64]):
            for i in y.dom:
                y[i] = rshift(x[i], np.int64(63))

        art = build_library(
            [k_abs64, k_rshift63], tmp_path / "aot_i64", name="i64_ops", openmp=False
        )
        lib = AOTLibrary.load(art.shared_lib_path)

        i64_min = np.iinfo(np.int64).min
        i64_max = np.iinfo(np.int64).max
        x = np.array([7, -7, 0, i64_min, i64_max], np.int64)
        ya = np.zeros_like(x)
        ys = np.zeros_like(x)
        lib.k_abs64(x=x, y=ya)
        lib.k_rshift63(x=x, y=ys)
        np.testing.assert_array_equal(
            ya,
            np.array([7, 7, 0, i64_min, i64_max], np.int64),
        )
        np.testing.assert_array_equal(ys, np.array([0, -1, 0, -1, 0], np.int64))

    @pytest.mark.parametrize(
        ("dt", "shifts"),
        [
            (np.int8, (0, 1, 4, 7)),
            (np.int16, (0, 1, 8, 15)),
            (np.int32, (0, 1, 16, 31)),
            (np.int64, (0, 1, 31, 63)),
            (np.uint8, (0, 1, 4, 7)),
            (np.uint16, (0, 1, 8, 15)),
            (np.uint32, (0, 1, 16, 31)),
            (np.uint64, (0, 1, 31, 63)),
        ],
    )
    def test_rshift_and_lshift_all_integer_widths(
        self, dt: type, shifts: tuple[int, ...]
    ) -> None:
        if np.issubdtype(dt, np.signedinteger):
            vals = [7, -7, 0, -1, np.iinfo(dt).min, np.iinfo(dt).max]
        else:
            vals = [200, 128, 0, 1, np.iinfo(dt).max]
        x = np.array(vals, dtype=dt)

        for sh in shifts:
            @kernel
            def k_rs(x: Arr[Fin[_n], dt], y: Arr[Fin[_n], dt]):
                for i in y.dom:
                    y[i] = rshift(x[i], dt(sh))

            @kernel
            def k_ls(x: Arr[Fin[_n], dt], y: Arr[Fin[_n], dt]):
                for i in y.dom:
                    y[i] = lshift(x[i], dt(sh))

            for knl in (k_rs, k_ls):
                y_plain = np.zeros_like(x)
                y_lir = np.zeros_like(x)
                knl.compile()(x, y_plain)
                knl.compile(backend="lir")(x, y_lir)
                np.testing.assert_array_equal(y_lir, y_plain)

    def test_uint64_high_bit_div_mod_minmax_rshift_and_variable_shifts(self) -> None:
        @kernel
        def k_u64_div(
            a: Arr[Fin[_n], np.uint64],
            b: Arr[Fin[_n], np.uint64],
            y: Arr[Fin[_n], np.uint64],
        ):
            for i in y.dom:
                y[i] = a[i] // b[i]

        @kernel
        def k_u64_mod(
            a: Arr[Fin[_n], np.uint64],
            b: Arr[Fin[_n], np.uint64],
            y: Arr[Fin[_n], np.uint64],
        ):
            for i in y.dom:
                y[i] = a[i] % b[i]

        @kernel
        def k_u64_minmax(
            a: Arr[Fin[_n], np.uint64],
            b: Arr[Fin[_n], np.uint64],
            ymin: Arr[Fin[_n], np.uint64],
            ymax: Arr[Fin[_n], np.uint64],
        ):
            for i in a.dom:
                ymin[i] = min(a[i], b[i])
                ymax[i] = max(a[i], b[i])

        @kernel
        def k_u64_reduce_minmax(
            x: Arr[Fin[4], np.uint64], y: Arr[Fin[2], np.uint64]
        ):
            y[0] = reduce_min(x[i] for i in x.dom)
            y[1] = reduce_max(x[i] for i in x.dom)

        @kernel
        def k_var_shifts(
            x: Arr[Fin[_n], np.int64],
            s: Arr[Fin[_n], np.int64],
            yl: Arr[Fin[_n], np.int64],
            yr: Arr[Fin[_n], np.int64],
        ):
            for i in x.dom:
                yl[i] = lshift(x[i], s[i])
                yr[i] = rshift(x[i], s[i])

        a = np.array([2**63 + 1, 2**64 - 1], dtype=np.uint64)
        b = np.array([3, 2], dtype=np.uint64)
        yd, ym = np.zeros(2, np.uint64), np.zeros(2, np.uint64)
        k_u64_div.compile(backend="lir")(a, b, yd)
        np.testing.assert_array_equal(yd, a // b)

        a2 = np.array([2**63 + 1, 2**64 - 2], dtype=np.uint64)
        b2 = np.array([3, 7], dtype=np.uint64)
        k_u64_mod.compile(backend="lir")(a2, b2, ym)
        np.testing.assert_array_equal(ym, a2 % b2)

        a_mm = np.array([10, 2**63 + 5, 2**64 - 1, 5], dtype=np.uint64)
        b_mm = np.array([2**63 + 1, 2**63 + 4, 0, 2**64 - 2], dtype=np.uint64)
        ymin, ymax = np.zeros(4, np.uint64), np.zeros(4, np.uint64)
        k_u64_minmax.compile(backend="lir")(a_mm, b_mm, ymin, ymax)
        np.testing.assert_array_equal(ymin, np.minimum(a_mm, b_mm))
        np.testing.assert_array_equal(ymax, np.maximum(a_mm, b_mm))

        ymm = np.zeros(2, np.uint64)
        k_u64_reduce_minmax.compile(backend="lir", verify_readback=False)(a_mm, ymm)
        np.testing.assert_array_equal(
            ymm, np.array([5, 2**64 - 1], dtype=np.uint64)
        )

        xv = np.array([2, 2**62, -7, 7, 1], dtype=np.int64)
        sv = np.array([62, 1, 63, 63, 0], dtype=np.int64)
        yl_p, yr_p = np.zeros_like(xv), np.zeros_like(xv)
        yl_l, yr_l = np.zeros_like(xv), np.zeros_like(xv)
        k_var_shifts.compile()(xv, sv, yl_p, yr_p)
        k_var_shifts.compile(backend="lir")(xv, sv, yl_l, yr_l)
        np.testing.assert_array_equal(yl_l, yl_p)
        np.testing.assert_array_equal(yr_l, yr_p)

    def test_rint_popcount_clz_and_narrow_sub_mul_lshift_wrap_lir(self) -> None:
        @kernel
        def k_rint(x: Arr[Fin[_n], np.float64], y: Arr[Fin[_n], np.float64]):
            for i in y.dom:
                y[i] = rint(x[i])

        @kernel
        def k_bits32(
            x: Arr[Fin[_n], np.uint32],
            yp: Arr[Fin[_n], np.int32],
            yc: Arr[Fin[_n], np.int32],
        ):
            for i in x.dom:
                yp[i] = popcount(x[i])
                yc[i] = clz(x[i])

        @kernel
        def k_bits64(
            x: Arr[Fin[_n], np.uint64],
            yp: Arr[Fin[_n], np.int32],
            yc: Arr[Fin[_n], np.int32],
        ):
            for i in x.dom:
                yp[i] = popcount(x[i])
                yc[i] = clz(x[i])

        @kernel
        def k_u16_sub_i64(
            x: Arr[Fin[_n], np.uint16], y: Arr[Fin[_n], np.int64]
        ):
            for i in y.dom:
                y[i] = cast(x[i] - np.uint16(200), np.int64(0))

        @kernel
        def k_u8_lshift_i64(
            x: Arr[Fin[_n], np.uint8], y: Arr[Fin[_n], np.int64]
        ):
            for i in y.dom:
                y[i] = cast(lshift(x[i], np.uint8(1)), np.int64(0))

        xr = np.array([-2.5, -1.5, 0.5, 1.5, 2.5], dtype=np.float64)
        yr_p, yr_l = np.zeros_like(xr), np.zeros_like(xr)
        k_rint.compile()(xr, yr_p)
        k_rint.compile(backend="lir")(xr, yr_l)
        np.testing.assert_array_equal(yr_l, yr_p)

        x32 = np.array([0, 1, 0x80000000, 0xF0F00F0F, 0xFFFFFFFF], dtype=np.uint32)
        p32_p, c32_p = np.zeros(5, np.int32), np.zeros(5, np.int32)
        p32_l, c32_l = np.zeros(5, np.int32), np.zeros(5, np.int32)
        k_bits32.compile()(x32, p32_p, c32_p)
        k_bits32.compile(backend="lir")(x32, p32_l, c32_l)
        np.testing.assert_array_equal(p32_l, p32_p)
        np.testing.assert_array_equal(c32_l, c32_p)

        x64 = np.array([0, 1, 2**63, 2**64 - 1, 0x0123456789ABCDEF], dtype=np.uint64)
        p64_p, c64_p = np.zeros(5, np.int32), np.zeros(5, np.int32)
        p64_l, c64_l = np.zeros(5, np.int32), np.zeros(5, np.int32)
        k_bits64.compile()(x64, p64_p, c64_p)
        k_bits64.compile(backend="lir")(x64, p64_l, c64_l)
        np.testing.assert_array_equal(p64_l, p64_p)
        np.testing.assert_array_equal(c64_l, c64_p)

        xu16 = np.array([0, 1], dtype=np.uint16)
        yu16 = np.zeros(2, np.int64)
        k_u16_sub_i64.compile(backend="lir")(xu16, yu16)
        np.testing.assert_array_equal(yu16, np.array([65336, 65337], np.int64))

        xu8 = np.array([200, 100], dtype=np.uint8)
        yu8 = np.zeros(2, np.int64)
        k_u8_lshift_i64.compile(backend="lir")(xu8, yu8)
        np.testing.assert_array_equal(yu8, np.array([144, 200], np.int64))


# ---------------------------------------------------------------------------
# 2. Disjoint-write bypass sealing (compound non-injective claims)
# ---------------------------------------------------------------------------


@kernel(non_polyhedral=True)
def _k_scatter_perm(
    p: Arr[Fin[_n], Fin[_n]], x: Arr[Fin[_n], Real], y: Arr[Fin[_n], Real]
):
    for i in x.dom:
        y[p[i]] = x[i]


@kernel(non_polyhedral=True)
def _k_scatter_mod(
    p: Arr[Fin[_n], Fin[_n]], x: Arr[Fin[_n], Real], y: Arr[Fin[_n], Real]
):
    for i in x.dom:
        y[p[i] % 2] = x[i]


class TestDisjointWriteNonInjectiveSealing:
    """Non-injective compound claims can never stamp ``'Lean-proved'``."""

    @pytest.mark.parametrize(
        ("label", "lhs_fn", "rhs_fn"),
        [
            (
                "2*i + p[i]%2 != 2*j + p[j]%2",
                lambda i, p: Add((Product((2, i)), Remainder(Subscript(p, i), 2))),
                lambda j, p: Add((Product((2, j)), Remainder(Subscript(p, j), 2))),
            ),
            (
                "i + 0*p[i] != j + 0*p[j]",
                lambda i, p: Add((i, Product((0, Subscript(p, i))))),
                lambda j, p: Add((j, Product((0, Subscript(p, j))))),
            ),
        ],
    )
    def test_tautological_compound_ast_claims_never_lean_proved(
        self, label: str, lhs_fn, rhs_fn
    ) -> None:
        iv, jv, pv = Var("i"), Var("j"), Var("p")
        term = Forall(
            ((iv, LInt), (jv, LInt)),
            Comparison(lhs_fn(iv, pv), "!=", rhs_fn(jv, pv)),
            guard=Comparison(iv, "!=", jv),
        )
        fact = Fact(
            id=f"claim:taut:{label}",
            kind="claim",
            statement=label,
            term=term,
            status=Status.CERTIFIED,
            decided_by="lean4",
        )
        # Never inferred as Lean-proved via constructor or from_lanky.
        c_ctor = DisjointWriteContract("i", ("y",), witness=fact)
        c_from = DisjointWriteContract.from_lanky(fact, loop_var="i", buffers=("y",))
        assert c_ctor.evidence == "Lanky-contract"
        assert c_from.evidence == "Lanky-contract"

        # Explicitly requesting evidence="Lean-proved" is refused.
        with pytest.raises(LIRTransformError, match="disjoint-write"):
            DisjointWriteContract(
                "i", ("y",), witness=fact, evidence="Lean-proved"
            )

        # parallelize_disjoint, schedule_dynamic, and compile never stamp Lean-proved.
        s_par = (
            Schedule(_k_scatter_perm)
            .optimize_lir()
            .parallelize_disjoint("i", contract=c_from)
        )
        assert "Lean-proved" not in [h.evidence for h in s_par._lir_schedule.history]
        assert "Lean-proved" not in s_par.compile().evidence

        s_dyn = (
            Schedule(_k_scatter_perm)
            .optimize_lir()
            .schedule_dynamic("i", policy="guided", contract=c_from)
        )
        assert "Lean-proved" not in [h.evidence for h in s_dyn._lir_schedule.history]

    def test_tautological_claim_file_never_lean_proved(self, tmp_path: Path) -> None:
        claim_file = tmp_path / "taut_claims.py"
        claim_file.write_text(
            "from __future__ import annotations\n"
            "from lanky import Fin, Fn, Int, Nat, claim\n\n"
            "@claim\n"
            "def parity_bypass(n: Nat, p: Fn[Fin[n], Int]) -> "
            "all(2 * i + p(i) % 2 != 2 * j + p(j) % 2 "
            "for i in Fin[n] for j in Fin[n] if i != j): ...\n\n"
            "@claim\n"
            "def zero_mul_bypass(n: Nat, p: Fn[Fin[n], Int]) -> "
            "all(i + 0 * p(i) != j + 0 * p(j) "
            "for i in Fin[n] for j in Fin[n] if i != j): ...\n",
            encoding="utf-8",
        )
        facts = [f for f in lanky.check(str(claim_file)) if f.id.startswith("claim:")]
        assert len(facts) == 2
        for raw_fact in facts:
            proved = raw_fact.with_status(Status.CERTIFIED, decided_by="lean4")
            c = DisjointWriteContract.from_lanky(
                proved, loop_var="i", buffers=("y",)
            )
            assert c.evidence == "Lanky-contract"
            with pytest.raises(LIRTransformError, match="disjoint-write"):
                DisjointWriteContract(
                    "i", ("y",), witness=proved, evidence="Lean-proved"
                )

    def test_p_injectivity_does_not_authorize_mod_scatter(self) -> None:
        p_inj = Fact(
            id="claim:p_inj",
            kind="disjoint-writes",
            statement="forall i != j, p[i] != p[j]",
            status=Status.CERTIFIED,
            decided_by="lean4",
        )
        c = DisjointWriteContract("i", ("y",), witness=p_inj)
        assert c.evidence == "Lean-proved"
        with pytest.raises(LIRTransformError, match="does not match"):
            Schedule(_k_scatter_mod).optimize_lir().parallelize_disjoint(
                "i", contract=c
            )

    def test_extra_index_or_tighter_bound_hypotheses_never_lean_proved(
        self, tmp_path: Path
    ) -> None:
        """Extra index hypotheses (``i <= j and j <= i``, ``i < 1 and j < 1``,
        ``i == j``, ``i < 2``, ``n <= 1``) must never earn ``'Lean-proved'``."""
        claim_file = tmp_path / "extra_hyp_claims.py"
        claim_file.write_text(
            "from __future__ import annotations\n"
            "from lanky import Fin, Fn, Int, Nat, claim\n\n"
            "@claim\n"
            "def order_antisym(n: Nat, p: Fn[Fin[n], Int]) -> "
            "all(i == j for i in Fin[n] for j in Fin[n] "
            "if p(i) == p(j) if i <= j if j <= i): ...\n\n"
            "@claim\n"
            "def narrow_lt1(n: Nat, p: Fn[Fin[n], Int]) -> "
            "all(i == j for i in Fin[n] for j in Fin[n] "
            "if p(i) == p(j) if i < 1 if j < 1): ...\n\n"
            "@claim\n"
            "def self_eq_hyp(n: Nat, p: Fn[Fin[n], Int]) -> "
            "all(i == j for i in Fin[n] for j in Fin[n] "
            "if p(i) == p(j) if i == j): ...\n\n"
            "@claim\n"
            "def narrow_lt2(n: Nat, p: Fn[Fin[n], Int]) -> "
            "all(p(i) != p(j) for i in Fin[n] for j in Fin[n] "
            "if i != j if i < 2 if j < 2): ...\n\n"
            "@claim\n"
            "def small_n_hyp(n: Nat, p: Fn[Fin[n], Int]) -> "
            "all(i == j for i in Fin[n] for j in Fin[n] "
            "if p(i) == p(j) if n <= 1): ...\n\n"
            "@claim\n"
            "def empty_ge_n(n: Nat, p: Fn[Fin[n], Int]) -> "
            "all(p(i) != p(j) for i in Fin[n] for j in Fin[n] "
            "if i != j if i >= n): ...\n",
            encoding="utf-8",
        )
        facts = [f for f in lanky.check(str(claim_file)) if f.id.startswith("claim:")]
        assert len(facts) == 6
        for raw_fact in facts:
            proved = raw_fact.with_status(Status.PROVED, decided_by="lean")
            c = DisjointWriteContract("i", ("y",), witness=proved)
            assert c.evidence == "Lanky-contract", (
                f"{raw_fact.owner} leaked {c.evidence!r}"
            )
            with pytest.raises(LIRTransformError, match="disjoint-write"):
                DisjointWriteContract(
                    "i", ("y",), witness=proved, evidence="Lean-proved"
                )
            s = (
                Schedule(_k_scatter_perm)
                .optimize_lir()
                .parallelize_disjoint("i", contract=c)
            )
            assert "Lean-proved" not in s.compile().evidence

        # Exact domain range bounds (0 <= i < n, 0 <= j < n) still preserve Lean-proved.
        valid_file = tmp_path / "exact_domain_bounds.py"
        valid_file.write_text(
            "from __future__ import annotations\n"
            "from lanky import Fin, Fn, Int, Nat, claim\n\n"
            "@claim\n"
            "def exact_fin_bounds(n: Nat, p: Fn[Fin[n], Int]) -> "
            "all(p(i) != p(j) for i in Fin[n] for j in Fin[n] "
            "if 0 <= i if i < n if 0 <= j if j < n if i != j): ...\n\n"
            "@claim\n"
            "def exact_int_bounds(n: Nat, p: Fn[Int, Int]) -> "
            "all(p(i) != p(j) for i in Int for j in Int "
            "if 0 <= i if i < n if 0 <= j if j < n if i != j): ...\n",
            encoding="utf-8",
        )
        valid_facts = [
            f for f in lanky.check(str(valid_file)) if f.id.startswith("claim:")
        ]
        assert len(valid_facts) == 2
        for raw_fact in valid_facts:
            proved = raw_fact.with_status(Status.PROVED, decided_by="lean")
            c = DisjointWriteContract("i", ("y",), witness=proved)
            assert c.evidence == "Lean-proved"


# ---------------------------------------------------------------------------
# 3. distribute_mpi initial output preservation & partial reduce_op="sum"
# ---------------------------------------------------------------------------


@kernel
def _k_mpi_addto(x: Arr[Fin[_n], Real], y: Arr[Fin[_n], Real]):
    for i in y.dom:
        y[i] += x[i]


@kernel
def _k_mpi_sum_slot1(x: Arr[Fin[_n], Real], y: Arr[Fin[3], Real]):
    y[1] = reduce_sum(x[i] for i in x.dom)


@kernel
def _k_mpi_sum_slot1_guarded(
    x: Arr[Fin[_n], Real], flag: Arr[Fin[4], Real], y: Arr[Fin[3], Real]
):
    if flag[0] > 0.0:
        y[1] = reduce_sum(x[i] for i in x.dom)


@kernel
def _k_mpi_scaled_sum(
    x: Arr[Fin[_n], Real], w: Arr[Fin[4], Real], y: Arr[Fin[1], Real]
):
    y[0] = w[0] * reduce_sum(x[i] for i in x.dom)


class TestDistributeMPIOutputInitialization:
    """``distribute_mpi`` preserves initial outputs and untouched reduction cells."""

    def test_partitioned_accumulate_preserves_initial_output(self) -> None:
        s = Schedule(_k_mpi_addto).distribute_mpi(
            axis=0,
            distributed_inputs=("x",),
            distributed_outputs=("y",),
            strict_soundness=True,
        )
        x = np.array([1.0, -2.0, 3.0, 4.0, 5.0, 6.0])
        expected = np.array([8.0, 5.0, 10.0, 11.0, 12.0, 13.0])
        for n_ranks in (1, 2, 4):
            for _ in range(3):
                y = np.full(6, 7.0)
                out, _ = s.run_global_loopback(
                    n_ranks, inputs={"x": x}, outputs={"y": y}
                )
                np.testing.assert_array_equal(out["y"], expected)
                np.testing.assert_array_equal(y, expected)

    def test_partial_reduce_preserves_untouched_elements_loopback_and_run(
        self,
    ) -> None:
        s = Schedule(_k_mpi_sum_slot1).distribute_mpi(
            axis=0, reduce_op="sum", strict_soundness=True
        )
        x = np.array([1.0, -2.0, 3.0, 4.0, 5.0, 6.0])
        expected = np.array([7.0, 17.0, 7.0])

        # Loopback across 1, 2, 4, and 8 ranks (including empty ranks!).
        for n_ranks in (1, 2, 4, 8):
            y = np.array([7.0, 7.0, 7.0])
            out, _ = s.run_global_loopback(
                n_ranks, inputs={"x": x}, outputs={"y": y}
            )
            np.testing.assert_array_equal(out["y"], expected)

        # Direct DistributedMPISchedule.run() on 2 and 8 ranks.
        for n_ranks in (2, 8):
            def _entry(comm):
                part = s.partition(len(x), comm.size)
                sub = part.for_rank(comm.rank)
                x_loc = np.ascontiguousarray(x[sub.owned.start : sub.owned.end])
                y_loc = np.array([7.0, 7.0, 7.0])
                return s.run(
                    comm,
                    inputs={"x": x_loc},
                    outputs={"y": y_loc},
                    total_size=len(x),
                )

            per_rank = LoopbackMPIComm.run_world(n_ranks, _entry)
            for out_d, _ in per_rank:
                np.testing.assert_array_equal(out_d["y"], expected)

    def test_guarded_partial_reduce_and_no_distributed_inputs_strict(self) -> None:
        x = np.array([1.0, -2.0, 3.0, 4.0, 5.0, 6.0])
        sg = Schedule(_k_mpi_sum_slot1_guarded).distribute_mpi(
            axis=0, reduce_op="sum", strict_soundness=True
        )
        for flag_val, exp in ((1.0, [7.0, 17.0, 7.0]), (-1.0, [7.0, 7.0, 7.0])):
            y = np.array([7.0, 7.0, 7.0])
            out, _ = sg.run_global_loopback(
                2,
                inputs={"x": x, "flag": np.array([flag_val, 0.0, 0.0, 0.0])},
                outputs={"y": y},
            )
            np.testing.assert_array_equal(out["y"], np.array(exp))

        # Constant-size array w[4] is never misclassified as distributed when len(x)==4.
        sc = Schedule(_k_mpi_scaled_sum).distribute_mpi(
            axis=0, reduce_op="sum", strict_soundness=True
        )
        out_sc, _ = sc.run_global_loopback(
            2,
            inputs={
                "w": np.array([2.0, 0.0, 0.0, 0.0]),
                "x": np.array([1.0, 2.0, 3.0, 4.0]),
            },
            outputs={"y": np.zeros(1)},
        )
        np.testing.assert_array_equal(out_sc["y"], np.array([20.0]))


# ---------------------------------------------------------------------------
# 4. LIR / AOT numeric semantics, strict readback, and bounds-check UX/export
# ---------------------------------------------------------------------------


class TestLIRAOTNumericAndBoundsPolish:
    """Float ``%``/``//``, narrow uint wraparound, strict readback, and AOT bounds."""

    def test_float_floored_mod_and_floordiv_lir_and_aot(self, tmp_path: Path) -> None:
        @kernel
        def k_fmod64(x: Arr[Fin[_n], np.float64], y: Arr[Fin[_n], np.float64]):
            for i in y.dom:
                y[i] = x[i] % 3.0

        @kernel
        def k_fmod32(x: Arr[Fin[_n], np.float32], y: Arr[Fin[_n], np.float32]):
            for i in y.dom:
                y[i] = x[i] % np.float32(3.0)

        @kernel
        def k_fdiv64(x: Arr[Fin[_n], np.float64], y: Arr[Fin[_n], np.float64]):
            for i in y.dom:
                y[i] = x[i] // 0.1

        xf64 = np.array([-0.5, 4.0, -4.0, 0.0, -3.0], dtype=np.float64)
        y_plain = np.zeros_like(xf64)
        y_lir = np.zeros_like(xf64)
        k_fmod64.compile()(xf64, y_plain)
        k_fmod64.compile(backend="lir")(xf64, y_lir)
        np.testing.assert_allclose(y_lir, np.array([2.5, 1.0, 2.0, 0.0, 0.0]))
        np.testing.assert_allclose(y_lir, y_plain)

        xf32 = xf64.astype(np.float32)
        y32_p, y32_l = np.zeros_like(xf32), np.zeros_like(xf32)
        k_fmod32.compile()(xf32, y32_p)
        k_fmod32.compile(backend="lir")(xf32, y32_l)
        np.testing.assert_allclose(y32_l, y32_p)

        xd = np.array([2.5, -2.5, 0.3, 0.0], dtype=np.float64)
        yd_p, yd_l = np.zeros_like(xd), np.zeros_like(xd)
        k_fdiv64.compile()(xd, yd_p)
        k_fdiv64.compile(backend="lir")(xd, yd_l)
        np.testing.assert_array_equal(yd_l, np.array([24.0, -25.0, 2.0, 0.0]))
        np.testing.assert_array_equal(yd_l, yd_p)

        art = build_library(
            [k_fmod64, k_fdiv64], tmp_path / "aot_fp", name="fp_ops", openmp=False
        )
        lib = AOTLibrary.load(art.shared_lib_path)
        ya_m, ya_d = np.zeros_like(xf64), np.zeros_like(xd)
        lib.k_fmod64(x=xf64, y=ya_m)
        lib.k_fdiv64(x=xd, y=ya_d)
        np.testing.assert_allclose(ya_m, np.array([2.5, 1.0, 2.0, 0.0, 0.0]))
        np.testing.assert_array_equal(ya_d, np.array([24.0, -25.0, 2.0, 0.0]))

    def test_uint8_and_uint16_wraparound_in_lir(self) -> None:
        @kernel
        def k_u8_to_i32(x: Arr[Fin[_n], np.uint8], y: Arr[Fin[_n], np.int32]):
            for i in y.dom:
                y[i] = x[i] + x[i]

        @kernel
        def k_u8_div(x: Arr[Fin[_n], np.uint8], y: Arr[Fin[_n], np.uint8]):
            for i in y.dom:
                y[i] = (x[i] + x[i]) // np.uint8(2)

        @kernel
        def k_u16_to_i32(x: Arr[Fin[_n], np.uint16], y: Arr[Fin[_n], np.int32]):
            for i in y.dom:
                y[i] = x[i] + x[i]

        xu8 = np.array([200, 100, 255], dtype=np.uint8)
        y_i32_p, y_i32_l = np.zeros(3, dtype=np.int32), np.zeros(3, dtype=np.int32)
        k_u8_to_i32.compile()(xu8, y_i32_p)
        k_u8_to_i32.compile(backend="lir")(xu8, y_i32_l)
        np.testing.assert_array_equal(y_i32_l, np.array([144, 200, 254], np.int32))
        np.testing.assert_array_equal(y_i32_l, y_i32_p)

        y_d_p, y_d_l = np.zeros(3, dtype=np.uint8), np.zeros(3, dtype=np.uint8)
        k_u8_div.compile()(xu8, y_d_p)
        k_u8_div.compile(backend="lir")(xu8, y_d_l)
        np.testing.assert_array_equal(y_d_l, np.array([72, 100, 127], np.uint8))
        np.testing.assert_array_equal(y_d_l, y_d_p)

        xu16 = np.array([40000, 65535, 100], dtype=np.uint16)
        y16_p, y16_l = np.zeros(3, dtype=np.int32), np.zeros(3, dtype=np.int32)
        k_u16_to_i32.compile()(xu16, y16_p)
        k_u16_to_i32.compile(backend="lir")(xu16, y16_l)
        np.testing.assert_array_equal(y16_l, y16_p)

    def test_integer_add_strict_lir_readback(self) -> None:
        @kernel
        def k_intadd(
            x: Arr[Fin[_n], np.int64],
            z: Arr[Fin[_n], np.int64],
            y: Arr[Fin[_n], np.int64],
        ):
            for i in y.dom:
                y[i] = x[i] + z[i]

        fn = compile_lir_c_cached(
            Schedule(k_intadd), openmp=False, verify_readback="strict"
        )
        assert "readback-checked" in fn.evidence
        x = np.array([1, -5, 10], dtype=np.int64)
        z = np.array([4, 9, -3], dtype=np.int64)
        y = np.zeros(3, dtype=np.int64)
        fn(x, z, y)
        np.testing.assert_array_equal(y, x + z)

    def test_bounds_check_error_names_array_and_aot_exports_plain_and_guarded(
        self, tmp_path: Path
    ) -> None:
        @kernel(non_polyhedral=True)
        def k_plain_ix(
            x: Arr[Fin[_n], Real],
            ix: Arr[Fin[_n], np.int64],
            y: Arr[Fin[_m], Real],
        ):
            for i in x.dom:
                y[ix[i]] = x[i]

        @kernel(non_polyhedral=True)
        def k_guard_ix(
            x: Arr[Fin[_n], Real],
            ix: Arr[Fin[_n], np.int64],
            y: Arr[Fin[_m], Real],
        ):
            for i in x.dom:
                if ix[i] >= 0:
                    y[ix[i]] = x[i]

        for name, knl in (("k_plain_ix", k_plain_ix), ("k_guard_ix", k_guard_ix)):
            for bkw in ({}, {"backend": "lir"}):
                fn = knl.compile(**bkw)
                with pytest.raises(IndexError) as exc_info:
                    fn(
                        np.array([1.0, 2.0]),
                        np.array([0, 99], dtype=np.int64),
                        np.zeros(2),
                    )
                msg = str(exc_info.value)
                assert "'y'" in msg and "99" in msg, msg

            art = build_library(
                [Schedule(knl)],
                tmp_path / f"aot_{name}",
                name=f"lib_{name}",
                openmp=False,
                strict_soundness=False,
            )
            bc_name = f"{name}_loopty_bounds_check"
            assert bc_name in art.header_path.read_text(encoding="utf-8")
            assert bc_name in art.source_path.read_text(encoding="utf-8")

            lib = AOTLibrary.load(art.shared_lib_path)
            with pytest.raises(IndexError) as aot_exc:
                getattr(lib, name)(
                    x=np.array([1.0, 2.0]),
                    ix=np.array([0, 99], dtype=np.int64),
                    y=np.zeros(2),
                )
            aot_msg = str(aot_exc.value)
            assert "'y'" in aot_msg and "99" in aot_msg, aot_msg

            # Freestanding C symbol works directly without Python helpers.
            c_bc = getattr(lib._cdll, bc_name)
            x_a = np.array([1.0, 2.0])
            ix_bad = np.array([0, 99], dtype=np.int64)
            ix_ok = np.array([0, 1], dtype=np.int64)
            y_a = np.zeros(2)
            assert c_bc(x_a.ctypes.data, ix_bad.ctypes.data, y_a.ctypes.data, 2, 2) == 1
            assert c_bc(x_a.ctypes.data, ix_ok.ctypes.data, y_a.ctypes.data, 2, 2) == 0

    def test_ubsan_clean_shifts_abs_uint64_and_narrow_wrap(
        self, tmp_path: Path
    ) -> None:
        """Emitted LIR C99 runs cleanly under -fsanitize=undefined with zero UB."""
        cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
        if cc is None:
            pytest.skip("No C compiler available for UBSan check")

        # Verify compiler + libubsan work on this host.
        probe_c = tmp_path / "probe.c"
        probe_bin = tmp_path / "probe"
        probe_c.write_text("int main(void) { return 0; }\n", encoding="utf-8")
        probe = subprocess.run(
            [cc, "-fsanitize=undefined", "-fno-sanitize-recover=undefined",
             str(probe_c), "-o", str(probe_bin)],
            capture_output=True,
            text=True,
        )
        if probe.returncode != 0:
            pytest.skip(f"Compiler lacks UBSan runtime: {probe.stderr.strip()}")

        @kernel
        def k_ub_abs_i64(x: Arr[Fin[_n], np.int64], y: Arr[Fin[_n], np.int64]):
            for i in y.dom:
                y[i] = abs(x[i])

        @kernel
        def k_ub_rshift_i64(
            x: Arr[Fin[_n], np.int64],
            s: Arr[Fin[_n], np.int64],
            y: Arr[Fin[_n], np.int64],
        ):
            for i in y.dom:
                y[i] = rshift(x[i], s[i])

        @kernel
        def k_ub_lshift_i32(
            x: Arr[Fin[_n], np.int32],
            s: Arr[Fin[_n], np.int32],
            y: Arr[Fin[_n], np.int32],
        ):
            for i in y.dom:
                y[i] = lshift(x[i], s[i])

        @kernel
        def k_ub_lshift_i64(
            x: Arr[Fin[_n], np.int64],
            s: Arr[Fin[_n], np.int64],
            y: Arr[Fin[_n], np.int64],
        ):
            for i in y.dom:
                y[i] = lshift(x[i], s[i])

        @kernel
        def k_ub_u64_div(
            x: Arr[Fin[_n], np.uint64],
            d: Arr[Fin[_n], np.uint64],
            q: Arr[Fin[_n], np.uint64],
        ):
            for i in q.dom:
                q[i] = x[i] // d[i]

        @kernel
        def k_ub_u64_mod(
            x: Arr[Fin[_n], np.uint64],
            d: Arr[Fin[_n], np.uint64],
            r: Arr[Fin[_n], np.uint64],
        ):
            for i in r.dom:
                r[i] = x[i] % d[i]

        art = build_library(
            [
                Schedule(k_ub_abs_i64),
                Schedule(k_ub_rshift_i64),
                Schedule(k_ub_lshift_i32),
                Schedule(k_ub_lshift_i64),
                Schedule(k_ub_u64_div),
                Schedule(k_ub_u64_mod),
            ],
            tmp_path / "aot_ubsan",
            name="ubsan_ops",
            openmp=False,
            build_shared=False,
        )

        driver_c = tmp_path / "ubsan_driver.c"
        driver_bin = tmp_path / "ubsan_driver"
        driver_c.write_text(
            f'#include "{art.header_path.name}"\n'
            "#include <limits.h>\n"
            "#include <stdint.h>\n"
            "#include <stdio.h>\n"
            "int main(void) {\n"
            "    int64_t xa[4] = {7, -7, 0, INT64_MIN};\n"
            "    int64_t ya[4] = {0};\n"
            "    k_ub_abs_i64(xa, ya, 4);\n"
            "    if (ya[0] != 7 || ya[1] != 7 || ya[2] != 0) return 1;\n"
            "    int64_t s64[4] = {0, 1, 62, 63};\n"
            "    int64_t yr[4] = {0};\n"
            "    k_ub_rshift_i64(xa, s64, yr, 4);\n"
            "    if (yr[0] != 7 || yr[1] != -4"
            " || yr[2] != 0 || yr[3] != -1) return 2;\n"
            "    int32_t x32[4] = {1, 2, -1, 1 << 30};\n"
            "    int32_t s32[4] = {31, 30, 5, 1};\n"
            "    int32_t y32[4] = {0};\n"
            "    k_ub_lshift_i32(x32, s32, y32, 4);\n"
            "    if (y32[0] != INT32_MIN || y32[2] != -32) return 3;\n"
            "    int64_t xl[3] = {1, 2, -1};\n"
            "    int64_t sl[3] = {63, 62, 7};\n"
            "    int64_t yl[3] = {0};\n"
            "    k_ub_lshift_i64(xl, sl, yl, 3);\n"
            "    if (yl[0] != INT64_MIN || yl[2] != -128) return 4;\n"
            "    uint64_t xu[2] = {UINT64_MAX, (1ULL << 63) + 5ULL};\n"
            "    uint64_t du[2] = {3ULL, 2ULL};\n"
            "    uint64_t qu[2] = {0}, ru[2] = {0};\n"
            "    k_ub_u64_div(xu, du, qu, 2);\n"
            "    k_ub_u64_mod(xu, du, ru, 2);\n"
            "    if (qu[0] != UINT64_MAX / 3ULL"
            " || ru[0] != UINT64_MAX % 3ULL) return 5;\n"
            "    if (qu[1] != (1ULL << 62) + 2ULL || ru[1] != 1ULL) return 6;\n"
            "    return 0;\n"
            "}\n",
            encoding="utf-8",
        )
        comp = subprocess.run(
            [
                cc,
                "-std=c99",
                "-O1",
                "-fsanitize=undefined",
                "-fno-sanitize-recover=undefined",
                f"-I{art.header_path.parent}",
                str(art.source_path),
                str(driver_c),
                "-o",
                str(driver_bin),
                "-lm",
            ],
            capture_output=True,
            text=True,
        )
        assert comp.returncode == 0, f"UBSan compile failed:\n{comp.stderr}"
        run = subprocess.run([str(driver_bin)], capture_output=True, text=True)
        assert run.returncode == 0, (
            f"UBSan run failed (rc={run.returncode}):\n"
            f"stdout={run.stdout}\nstderr={run.stderr}"
        )
        assert "runtime error:" not in run.stderr, run.stderr

    def test_c_stdlib_named_kernel_div_compiles_across_all_backends(
        self, tmp_path: Path
    ) -> None:
        """A kernel named ``div`` (colliding with ``<stdlib.h>``) builds cleanly."""

        @kernel
        def div(a: Arr[Fin[_n], np.int64], y: Arr[Fin[_n], np.int64]):
            for i in a.dom:
                y[i] = a[i] // 2

        a = np.array([4, 6, -5, 0], dtype=np.int64)
        expected = a // 2
        for fn in (
            Schedule(div).compile(),
            Schedule(div).compile(backend="lir"),
            Schedule(div).optimize_lir().compile(),
        ):
            y = np.zeros_like(a)
            fn(a=a, y=y)
            np.testing.assert_array_equal(y, expected)

        art = build_library([Schedule(div)], tmp_path / "aot_div", name="div_lib")
        lib = AOTLibrary.load(art.shared_lib_path)
        y_aot = np.zeros_like(a)
        lib.div(a=a, y=y_aot)
        np.testing.assert_array_equal(y_aot, expected)

    def test_mpi_per_element_data_guard_refused_strict_and_raw_callable_no_collision(
        self,
    ) -> None:
        """Per-element data-dependent guarded reductions refuse cleanly, while
        affine-sliced reductions and raw callables never drop ``~y_init`` ranks."""
        from loopty.pipeline.mpi import DistributedMPISchedule, MPIPartitionError

        @kernel
        def k_per_elem_guard(
            x: Arr[Fin[_n], Fin[_m], Real],
            w: Arr[Fin[_n], Real],
            flag: Arr[Fin[_m], Real],
            y: Arr[Fin[_m], Real],
        ):
            for j in y.dom:
                if flag[j] > 0.0:
                    y[j] = reduce_sum(x[i, j] * w[i] for i in w.dom)

        with pytest.raises(MPIPartitionError):
            sched = Schedule(k_per_elem_guard).distribute_mpi(
                axis=0,
                reduce_op="sum",
                strict_soundness=True,
                distributed_inputs=("x", "w"),
            )
            sched.run_global_loopback(
                2,
                inputs={
                    "x": np.ones((4, 3), dtype=np.float64),
                    "w": np.ones(4, dtype=np.float64),
                    "flag": np.array([1.0, -1.0, 1.0], dtype=np.float64),
                },
                outputs={"y": np.full(3, 7.0, dtype=np.float64)},
            )

        # Verify IR-level slice planner directly extracts exact rectangular slice
        # (slice(1, 3),) for `for j in y.dom: if j >= 1: y[j] = reduce_sum(...)`
        # without allocating any per-element written-mask array.
        from loopty.pipeline.mpi._reduction_plan import plan_reduced_output

        @kernel
        def k_affine_slice_red(
            x: Arr[Fin[_n], Fin[_m], Real],
            w: Arr[Fin[_n], Real],
            y: Arr[Fin[_m], Real],
        ):
            for j in y.dom:
                if j >= 1:
                    y[j] = reduce_sum(x[i, j] * w[i] for i in w.dom)

        plan_slice = plan_reduced_output(
            Schedule(k_affine_slice_red),
            "y",
            (3,),
            local_sizes={"n": 3, "m": 3},
            global_sizes={"n": 6, "m": 3},
            fixed={},
            inputs={},
            empty_rank=False,
        )
        assert plan_slice.exact is True
        assert len(plan_slice.stmts) == 1
        assert plan_slice.stmts[0].target == (slice(1, 3),)
        assert plan_slice.stmts[0].target_shape == (2,)
        assert plan_slice.stmts[0].needs_active_bit is False

        # Per-element data-dependent guard is marked non-exact by the IR planner.
        plan_dyn = plan_reduced_output(
            Schedule(k_per_elem_guard),
            "y",
            (3,),
            local_sizes={"n": 2, "m": 3},
            global_sizes={"n": 4, "m": 3},
            fixed={},
            inputs={"flag": np.array([1.0, -1.0, 1.0], dtype=np.float64)},
            empty_rank=False,
        )
        assert plan_dyn.exact is False

        # Guarded partial min into y[2] of 3-element float32 output reduces ONLY y[2].
        @kernel
        def k_one_min(x: Arr[Fin[_n], np.float32], y: Arr[Fin[3], np.float32]):
            if x.dom.size > 0:
                y[2] = reduce_min(x[i] for i in x.dom)

        x_f32 = np.array([1.0, -2.0, 3.0, 4.0, 5.0, 6.0], dtype=np.float32)
        s_min = Schedule(k_one_min).distribute_mpi(
            axis=0, reduce_op="min", strict_soundness=True
        )
        for n_ranks in (1, 2, 3, 8):
            out_m, _ = s_min.run_global_loopback(
                n_ranks,
                inputs={"x": x_f32.copy()},
                outputs={"y": np.full(3, 7.0, dtype=np.float32)},
            )
            np.testing.assert_array_equal(
                out_m["y"], np.array([7.0, 7.0, -2.0], dtype=np.float32)
            )

        # Raw non-Term callable fallback must never drop a rank whose result is ~y_init.
        def raw_max(x, y):
            if len(x) > 0:
                y[0] = int(np.max(x))

        raw_sched = DistributedMPISchedule(
            raw_max,
            axis=0,
            reduce_op="max",
            backend="native",
            distributed_inputs=("x",),
        )
        for n_ranks in (1, 2, 3):
            out, _ = raw_sched.run_global_loopback(
                n_ranks,
                inputs={"x": np.array([-1, -4, -3, -2], dtype=np.int64)},
                outputs={"y": np.array([0], dtype=np.int64)},
            )
            np.testing.assert_array_equal(out["y"], np.array([-1], dtype=np.int64))
