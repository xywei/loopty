# SPDX-License-Identifier: MIT
"""Regression & TCB wiring tests for loopty v0.21 Wave S2 (lanky v0.18.0 TCB).

Covers:
1. Absorbing-``REFUTED`` ``lanky.proof_ir.lattice`` wiring in
   ``verify/decided.py`` and ``Schedule.waive()``.
2. Compiler-generated disjoint-write ``lanky.proof_ir.Obligation`` + sealed
   ``LeanProofWitness`` digest binding in ``DisjointWriteContract``,
   ``parallelize_disjoint``, and ``schedule_dynamic``.
3. Semantic ``lanky.proof_ir.RankInvarianceObligation`` & 1-rank vs 2-rank
   homomorphism verification in ``distribute_mpi`` (refuting non-homomorphic
   ``reduce_op`` patterns while restoring valid bit-exact homomorphic programs).
"""

from __future__ import annotations

import shutil

import lanky
import numpy as np
import pytest
from lanky.backends.lean.witness import (
    LeanProofWitness,
    mint_witness_from_verified_oracle,
    verify_lean_source_and_mint_witness,
)
from lanky.ledger import Status
from lanky.proof_ir import (
    Certificate,
    EvidenceTier,
    Obligation,
    ProofStatus,
    RankInvarianceObligation,
    SoundnessError,
    can_waive,
    obligation_from_dict,
    obligation_to_dict,
    upgrade_to_lean_proved,
)

from loopty import (
    Arr,
    Fin,
    Int,
    Real,
    Schedule,
    dims,
    kernel,
    reduce_max,
    reduce_min,
    reduce_sum,
)
from loopty.ir.lir import I64, LIRLoad, LIRVar
from loopty.ir.lir_schedule.types import (
    DisjointWriteContract,
    LIRTransformError,
    build_disjoint_write_obligation,
)
from loopty.math import sqrt
from loopty.pipeline.mpi import MPIPartitionError
from loopty.verify._mpi_shift import build_rank_invariance_obligation
from loopty.verify.decided import (
    basis_of,
    fact_evidence_tier,
    fact_proof_status,
    merge_fact_evidence_tiers,
    refuse_refuted_basis,
    waive,
)
from loopty.verify.mpi_halo import check_mpi_halo_soundness

_n, _m = dims("n m")


# ---------------------------------------------------------------------------
# 1. Absorbing-REFUTED ProofStatus lattice wiring
# ---------------------------------------------------------------------------


@kernel
def _copy_oob(x: Arr[Fin[_n], Real], y: Arr[Fin[_m], Real]):
    for i in x.dom:
        y[i] = x[i]


@kernel(non_polyhedral=True)
def _indirect_scatter(
    x: Arr[Fin[_n], Real], idx: Arr[Fin[_n], Int], y: Arr[Fin[_m], Real]
):
    for i in x.dom:
        y[idx[i]] += x[i]


class TestAbsorbingRefutedLatticeWiring:
    """Loopty delegates REFUTED refusal and evidence meets to lanky.proof_ir.lattice."""

    def test_schedule_waive_raises_soundness_error_on_refuted_fact(self) -> None:
        s = Schedule(_copy_oob)
        refuted = [f for f in basis_of(s).open if f.status is Status.REFUTED]
        assert refuted
        for fact in refuted:
            assert fact_proof_status(fact) is ProofStatus.REFUTED
            assert not can_waive(fact_proof_status(fact))
            assert fact_evidence_tier(fact) is EvidenceTier.REFUTED
            with pytest.raises(SoundnessError, match="cannot waive a refuted fact"):
                s.waive(fact.id, reason="should fail via lattice")

    def test_ambient_waive_and_refuse_refuted_basis_enforce_absorbing_bottom(
        self,
    ) -> None:
        s = Schedule(_copy_oob)
        fact = next(f for f in basis_of(s).open if f.status is Status.REFUTED)
        with waive(fact.id, reason="ambient attempt"):
            b = basis_of(s)
            assert any(f.id == fact.id for f in b.open)
            assert not any(wf.id == fact.id for wf, _ in b.waived)
            with pytest.raises(SoundnessError, match="Refused"):
                refuse_refuted_basis(b, context="unit test")

    def test_merge_fact_evidence_tiers_absorbing_refuted(self) -> None:
        f_lean = lanky.Fact(
            id="f:lean",
            kind="claim",
            statement="ok",
            status=Status.CERTIFIED,
            decided_by="lean4",
        )
        f_isl = lanky.Fact(
            id="f:isl",
            kind="in-bounds",
            statement="ok",
            status=Status.DECIDED,
            decided_by="isl",
        )
        f_refuted = lanky.Fact(
            id="f:bad",
            kind="in-bounds",
            statement="oob",
            status=Status.REFUTED,
            decided_by="isl",
        )
        assert merge_fact_evidence_tiers([f_lean, f_isl]) is EvidenceTier.ISL_DECIDED
        assert (
            merge_fact_evidence_tiers([f_lean, f_isl, f_refuted])
            is EvidenceTier.REFUTED
        )
        assert merge_fact_evidence_tiers([]) is None

    def test_waive_undecided_still_permitted_by_lattice(self) -> None:
        s = Schedule(_indirect_scatter)
        undecided = [f for f in basis_of(s).open if f.status is not Status.REFUTED]
        assert undecided
        assert can_waive(fact_proof_status(undecided[0]))
        s_waived = s.waive(undecided[0].id, reason="caller guarantees idx < m")
        assert not basis_of(s_waived).open


# ---------------------------------------------------------------------------
# 2. Disjoint-Write Obligation + Sealed LeanProofWitness Digest Binding
# ---------------------------------------------------------------------------


@kernel(non_polyhedral=True)
def _perm_scatter(
    p: Arr[Fin[_n], Fin[_n]],
    x: Arr[Fin[_n], Real],
    y: Arr[Fin[_n], Real],
):
    for i in x.dom:
        y[p[i]] = x[i]


def _mint_test_witness(obligation_digest: str | None) -> LeanProofWitness:
    """Mint a genuine LeanProofWitness (via live Lean CLI if available)."""
    lean_src = (
        "theorem loopty_tcb_disjoint_ok : True := trivial\n"
        "#print axioms _root_.loopty_tcb_disjoint_ok\n"
    )
    if shutil.which("lean") is not None:
        w, detail, answered = verify_lean_source_and_mint_witness(
            lean_src,
            obligation_digest=obligation_digest,
            theorem_name="loopty_tcb_disjoint_ok",
            use_cli=True,
        )
        if w is not None and answered:
            return w
        raise AssertionError(f"Live Lean CLI failed unexpectedly: {detail}")
    return mint_witness_from_verified_oracle(
        lean_src,
        lean_version="v4.14.0",
        axioms=(),
        obligation_digest=obligation_digest,
        theorem_name="loopty_tcb_disjoint_ok",
    )


class TestDisjointWriteObligationAndLeanWitness:
    """Compiler-generated Obligation digests bind sealed LeanProofWitness tokens."""

    def test_build_disjoint_write_obligation_canonical_digest_and_roundtrip(
        self,
    ) -> None:
        ob_str = build_disjoint_write_obligation("i", "y", "p[i]", "n")
        ob_lir = build_disjoint_write_obligation(
            "i",
            "y",
            LIRLoad("p", (LIRVar("i", I64),), I64),
            LIRVar("n", I64),
        )
        ob_short = build_disjoint_write_obligation("i", "y", "p", "n")
        assert isinstance(ob_str, Obligation)
        assert len(ob_str.digest()) == 64
        assert ob_str.digest() == ob_lir.digest() == ob_short.digest()

        # Round-trip via lanky.proof_ir.serde preserves exact digest.
        rt = obligation_from_dict(obligation_to_dict(ob_str))
        assert rt.digest() == ob_str.digest()

        # Different index array or domain size produces a distinct digest.
        ob_q = build_disjoint_write_obligation("i", "y", "q[i]", "n")
        ob_m = build_disjoint_write_obligation("i", "y", "p[i]", "m")
        assert ob_q.digest() != ob_str.digest()
        assert ob_m.digest() != ob_str.digest()

    def test_genuine_lean_proof_witness_grants_lean_proved_and_runs_exact(
        self,
    ) -> None:
        ob = build_disjoint_write_obligation("i", "y", "p[i]", "n")
        witness = _mint_test_witness(ob.digest())

        # Direct LeanProofWitness binding.
        c_direct = DisjointWriteContract.from_lean_witness(
            witness, obligation=ob, loop_var="i", buffers=("y",)
        )
        assert c_direct.evidence == "Lean-proved"

        s_par = (
            Schedule(_perm_scatter)
            .optimize_lir()
            .parallelize_disjoint("i", contract=c_direct)
        )
        assert "Lean-proved" in [h.evidence for h in s_par._lir_schedule.history]
        fn = s_par.compile()
        assert "Lean-proved" in fn.evidence

        p = np.array([3, 0, 2, 1], dtype=np.int64)
        x = np.array([10.0, 20.0, 30.0, 40.0])
        y = np.zeros(4)
        fn(p=p, x=x, y=y)
        np.testing.assert_array_equal(y, np.array([20.0, 40.0, 30.0, 10.0]))

        # Live-witnessed Certificate produced via upgrade_to_lean_proved also works.
        base_cert = Certificate(
            obligation_id=ob.id,
            status="unproved",
            evidence_tier=None,
            metadata={"obligation_digest": ob.digest()},
        )
        upgraded = upgrade_to_lean_proved(base_cert, witness)
        assert upgraded.has_live_lean_witness
        c_cert = DisjointWriteContract.from_lanky(
            upgraded, loop_var="i", buffers=("y",), obligation=ob
        )
        assert c_cert.evidence == "Lean-proved"
        s_dyn = (
            Schedule(_perm_scatter)
            .optimize_lir()
            .schedule_dynamic("i", policy="guided", contract=c_cert)
        )
        assert "Lean-proved" in [h.evidence for h in s_dyn._lir_schedule.history]

    def test_forged_unbound_mismatched_and_deserialized_witnesses_refused(
        self,
    ) -> None:
        ob_p = build_disjoint_write_obligation("i", "y", "p[i]", "n")
        ob_q = build_disjoint_write_obligation("i", "y", "q[i]", "n")

        # 1. Forged duck-typed LeanProofWitness -> refused loudly!
        class FakeWitness:
            lean_version = "v4.14.0"
            file_sha256 = "0" * 64
            axioms = ()
            exit_code = 0
            has_sorry = False
            obligation_digest = ob_p.digest()

        FakeWitness.__name__ = "LeanProofWitness"
        with pytest.raises(LIRTransformError, match="forged or unsealed"):
            DisjointWriteContract(
                loop_var="i", buffers=("y",), witness=FakeWitness(), obligation=ob_p
            )

        # 2. Direct LeanProofWitness constructor is sealed by lanky.
        with pytest.raises(SoundnessError):
            LeanProofWitness(
                lean_version="v4.14.0",
                file_sha256="0" * 64,
                axioms=(),
                exit_code=0,
                has_sorry=False,
                obligation_digest=ob_p.digest(),
            )

        # 3. Genuine LeanProofWitness with no obligation_digest -> refused!
        w_unbound = _mint_test_witness(None)
        with pytest.raises(LIRTransformError, match="obligation_digest"):
            DisjointWriteContract(loop_var="i", buffers=("y",), witness=w_unbound)

        # 4. Genuine LeanProofWitness bound to wrong array q[i] -> refused both at
        #    contract construction (when obligation=ob_p) AND at loop check (even
        #    when contract omits obligation=)!
        w_wrong = _mint_test_witness(ob_q.digest())
        with pytest.raises(LIRTransformError, match="does not match"):
            DisjointWriteContract.from_lean_witness(
                w_wrong, obligation=ob_p, loop_var="i", buffers=("y",)
            )
        c_wrong_no_ob = DisjointWriteContract(
            loop_var="i", buffers=("y",), witness=w_wrong
        )
        assert c_wrong_no_ob.evidence == "Lean-proved"
        with pytest.raises(LIRTransformError, match="does not match"):
            Schedule(_perm_scatter).optimize_lir().parallelize_disjoint(
                "i", contract=c_wrong_no_ob
            )
        with pytest.raises(LIRTransformError, match="does not match"):
            Schedule(_perm_scatter).optimize_lir().schedule_dynamic(
                "i", policy="guided", contract=c_wrong_no_ob
            )

        # 5. Deserialized JSON Certificate has no live witness -> never Lean-proved!
        w_ok = _mint_test_witness(ob_p.digest())
        upgraded = upgrade_to_lean_proved(
            Certificate(
                obligation_id=ob_p.id,
                status="unproved",
                evidence_tier=None,
                metadata={"obligation_digest": ob_p.digest()},
            ),
            w_ok,
        )
        deser = Certificate.from_dict(upgraded.to_dict())
        assert deser.is_deserialized and not deser.has_live_lean_witness
        c_deser = DisjointWriteContract(
            loop_var="i", buffers=("y",), witness=deser, obligation=ob_p
        )
        assert c_deser.evidence == "Lanky-contract"
        with pytest.raises(LIRTransformError, match="Lean-proved"):
            DisjointWriteContract(
                loop_var="i",
                buffers=("y",),
                witness=deser,
                evidence="Lean-proved",
                obligation=ob_p,
            )

        # 6. REFUTED Certificate -> refused via lanky.proof_ir.lattice!
        c_refuted = Certificate(
            obligation_id=ob_p.id,
            status="refuted",
            evidence_tier=EvidenceTier.REFUTED,
            counterexample={"i_1": 0, "i_2": 1},
        )
        with pytest.raises(LIRTransformError, match="REFUTED"):
            DisjointWriteContract(loop_var="i", buffers=("y",), witness=c_refuted)


# ---------------------------------------------------------------------------
# 3. Semantic RankInvarianceObligation & Restored Homomorphic Reductions
# ---------------------------------------------------------------------------


@kernel
def _k_2max(x: Arr[Fin[_n], Real], y: Arr[Fin[1], Real]):
    if x.dom.size > 0:
        y[0] = 2.0 * reduce_max(x[i] for i in x.dom)


@kernel
def _k_2min(x: Arr[Fin[_n], Real], y: Arr[Fin[1], Real]):
    if x.dom.size > 0:
        y[0] = 2.0 * reduce_min(x[i] for i in x.dom)


@kernel
def _k_max_plus_max(x: Arr[Fin[_n], Real], y: Arr[Fin[1], Real]):
    if x.dom.size > 0:
        y[0] = reduce_max(x[i] for i in x.dom) + reduce_max(x[i] for i in x.dom)


@kernel
def _k_max_plus_const(x: Arr[Fin[_n], Real], y: Arr[Fin[1], Real]):
    if x.dom.size > 0:
        y[0] = 5.0 + reduce_max(x[i] for i in x.dom)


@kernel
def _k_neg_2max(x: Arr[Fin[_n], Real], y: Arr[Fin[1], Real]):
    if x.dom.size > 0:
        y[0] = -2.0 * reduce_max(x[i] for i in x.dom)


@kernel
def _k_max_x_plus_max_z(
    x: Arr[Fin[_n], Real], z: Arr[Fin[_n], Real], y: Arr[Fin[1], Real]
):
    if x.dom.size > 0:
        y[0] = reduce_max(x[i] for i in x.dom) + reduce_max(z[i] for i in z.dom)


@kernel
def _k_sum_times_small_arr(
    x: Arr[Fin[_n], Real], w: Arr[Fin[4], Real], y: Arr[Fin[1], Real]
):
    y[0] = w[0] * reduce_sum(x[i] for i in x.dom)


@kernel
def _k_max_times_small_arr(
    x: Arr[Fin[_n], Real], w: Arr[Fin[4], Real], y: Arr[Fin[1], Real]
):
    if x.dom.size > 0:
        y[0] = w[0] * reduce_max(x[i] for i in x.dom)


@kernel
def _k_sum_cond_stmt(
    x: Arr[Fin[_n], Real], flag: Arr[Fin[4], Real], y: Arr[Fin[1], Real]
):
    if flag[0] > 0.0:
        y[0] = reduce_sum(x[i] for i in x.dom)
    else:
        y[0] = 0.0


@kernel
def _k_sum_cond_expr(
    x: Arr[Fin[_n], Real], flag: Arr[Fin[4], Real], y: Arr[Fin[1], Real]
):
    y[0] = reduce_sum(x[i] for i in x.dom) if flag[0] > 0.0 else 0.0


@kernel
def _k_sum_cond_bad_else(
    x: Arr[Fin[_n], Real], flag: Arr[Fin[4], Real], y: Arr[Fin[1], Real]
):
    if flag[0] > 0.0:
        y[0] = reduce_sum(x[i] for i in x.dom)
    else:
        y[0] = 5.0


@kernel
def _k_post_scale_real(x: Arr[Fin[_n], Real], y: Arr[Fin[1], Real]):
    y[0] = reduce_sum(x[i] for i in x.dom)
    y[0] = 2.0 * y[0]


@kernel
def _k_post_scale_int(x: Arr[Fin[_n], Int], y: Arr[Fin[1], Int]):
    y[0] = reduce_sum(x[i] for i in x.dom)
    y[0] = 2 * y[0]


@kernel
def _k_post_scale_max(x: Arr[Fin[_n], Real], y: Arr[Fin[1], Real]):
    if x.dom.size > 0:
        y[0] = reduce_max(x[i] for i in x.dom)
        y[0] = 2.0 * y[0]


@kernel
def _k_post_neg_max(x: Arr[Fin[_n], Real], y: Arr[Fin[1], Real]):
    if x.dom.size > 0:
        y[0] = reduce_max(x[i] for i in x.dom)
        y[0] = -2.0 * y[0]


@kernel
def _k_post_floordiv(x: Arr[Fin[_n], Int], y: Arr[Fin[1], Int]):
    y[0] = reduce_sum(x[i] for i in x.dom)
    y[0] = y[0] // 2


@kernel
def _k_non_hom_5_plus_sum(x: Arr[Fin[_n], Real], y: Arr[Fin[1], Real]):
    y[0] = 5.0 + reduce_sum(x[i] for i in x.dom)


@kernel
def _k_non_hom_mod(x: Arr[Fin[_n], Int], y: Arr[Fin[1], Int]):
    y[0] = reduce_sum(x[i] for i in x.dom) % 5


@kernel
def _k_non_hom_sqrt(x: Arr[Fin[_n], Real], y: Arr[Fin[1], Real]):
    y[0] = sqrt(reduce_sum(x[i] * x[i] for i in x.dom))


@kernel
def _k_non_hom_sum_sq(x: Arr[Fin[_n], Real], y: Arr[Fin[1], Real]):
    y[0] = reduce_sum(x[i] for i in x.dom) * reduce_sum(x[i] for i in x.dom)


@kernel
def _k_non_hom_sum_plus_max(x: Arr[Fin[_n], Real], y: Arr[Fin[1], Real]):
    if x.dom.size > 0:
        y[0] = reduce_sum(x[i] for i in x.dom) + reduce_max(x[i] for i in x.dom)


@kernel
def _k_non_hom_chained(
    x: Arr[Fin[_n], Int], y: Arr[Fin[1], Int], z: Arr[Fin[1], Int]
):
    y[0] = reduce_sum(x[i] for i in x.dom)
    z[0] = reduce_sum(x[j] * y[0] for j in x.dom)


class TestSemanticRankInvarianceAndHomomorphism:
    """RankInvarianceObligation + semantic homomorphism in distribute_mpi."""

    def test_build_rank_invariance_obligation_refutes_and_passes(self) -> None:
        from lanky.ir import Subscript, Var

        i, n, x = Var("i"), Var("n"), Var("x")
        ob_idx = build_rank_invariance_obligation(
            "test:idx", Subscript(x, i) * i, axis=0, index_var="i", size_var="n",
            dist_arrays={"x"},
        )
        assert isinstance(ob_idx, RankInvarianceObligation)
        assert ob_idx.refute_two_rank().is_refuted

        ob_sz = build_rank_invariance_obligation(
            "test:sz", Subscript(x, i) / n, axis=0, index_var="i", size_var="n",
            dist_arrays={"x"},
        )
        assert isinstance(ob_sz, RankInvarianceObligation)
        assert ob_sz.refute_two_rank().is_refuted

        ob_ok = build_rank_invariance_obligation(
            "test:ok", 2 * Subscript(x, i) + 1, axis=0, index_var="i", size_var="n",
            dist_arrays={"x"},
        )
        assert isinstance(ob_ok, RankInvarianceObligation)
        assert not ob_ok.refute_two_rank().is_refuted

    @pytest.mark.parametrize(
        ("knl", "op", "kw"),
        [
            (_k_non_hom_5_plus_sum, "sum", {}),
            (_k_post_floordiv, "sum", {}),
            (_k_non_hom_mod, "sum", {}),
            (_k_non_hom_sqrt, "sum", {}),
            (_k_non_hom_sum_sq, "sum", {}),
            (_k_non_hom_sum_plus_max, "sum", {}),
            (_k_non_hom_sum_plus_max, "max", {}),
            (_k_non_hom_chained, "sum", {}),
            (_k_neg_2max, "max", {}),
            (_k_post_neg_max, "max", {}),
            (_k_max_x_plus_max_z, "max", {}),
            (_k_max_times_small_arr, "max", {"distributed_inputs": ("x",)}),
            (_k_sum_cond_bad_else, "sum", {"distributed_inputs": ("x",)}),
        ],
    )
    def test_non_homomorphic_patterns_refused_semantically(
        self, knl, op: str, kw: dict
    ) -> None:
        sched = Schedule(knl)
        res = check_mpi_halo_soundness(
            sched,
            axes=(0,),
            halos=((0, 0),),
            periodics=(False,),
            reduce_op=op,
            owner=knl.__name__,
            **kw,
        )
        assert res is not None and res.is_refuted
        assert res.primary_fact.status is Status.REFUTED
        with pytest.raises(MPIPartitionError):
            sched.distribute_mpi(
                axis=0, halo=0, reduce_op=op, strict_soundness=True, **kw
            )

    @pytest.mark.parametrize(
        ("knl", "op"),
        [
            (_k_2max, "max"),
            (_k_2min, "min"),
            (_k_max_plus_max, "max"),
            (_k_max_plus_const, "max"),
            (_k_post_scale_real, "sum"),
            (_k_post_scale_max, "max"),
        ],
    )
    def test_restored_real_homomorphic_patterns_bit_exact_1_2_4_ranks(
        self, knl, op: str
    ) -> None:
        # Exact dyadic floats ensure bit-exact associativity across 1, 2, 4 ranks.
        x = np.array(
            [-3.5, 1.25, 4.5, -0.75, 7.0, 2.0, -8.25, 5.5, 3.0, -1.5, 6.0, 0.5]
        )
        dsched = Schedule(knl).distribute_mpi(
            axis=0, halo=0, reduce_op=op, strict_soundness=True
        )
        ref, _ = dsched.run_global_loopback(
            1, inputs={"x": x}, outputs={"y": np.zeros(1)}
        )
        for ranks in (2, 4):
            got, _ = dsched.run_global_loopback(
                ranks, inputs={"x": x}, outputs={"y": np.zeros(1)}
            )
            np.testing.assert_array_equal(got["y"], ref["y"])

    def test_restored_int_post_scale_bit_exact_1_2_4_ranks(self) -> None:
        x = np.array([-5, 3, 7, -2, 11, 4, -9, 6, 2, -1, 8, 1], dtype=np.int64)
        dsched = Schedule(_k_post_scale_int).distribute_mpi(
            axis=0, halo=0, reduce_op="sum", strict_soundness=True
        )
        ref, _ = dsched.run_global_loopback(
            1, inputs={"x": x}, outputs={"y": np.zeros(1, dtype=np.int64)}
        )
        for ranks in (2, 4):
            got, _ = dsched.run_global_loopback(
                ranks, inputs={"x": x}, outputs={"y": np.zeros(1, dtype=np.int64)}
            )
            np.testing.assert_array_equal(got["y"], ref["y"])

    def test_restored_non_distributed_array_scale_and_guards_bit_exact(self) -> None:
        x = np.array([-2.0, 1.5, 4.0, -0.5, 6.0, 2.5, -3.0, 5.0, 1.0, -1.0, 3.5, 0.5])
        w = np.array([2.5, -1.0, 3.0, 0.5])

        # 1. Sum scaled by entry of small non-distributed array.
        d_w = Schedule(_k_sum_times_small_arr).distribute_mpi(
            axis=0,
            halo=0,
            reduce_op="sum",
            distributed_inputs=("x",),
            strict_soundness=True,
        )
        ref_w, _ = d_w.run_global_loopback(
            1, inputs={"x": x, "w": w}, outputs={"y": np.zeros(1)}
        )
        for ranks in (2, 4):
            got_w, _ = d_w.run_global_loopback(
                ranks, inputs={"x": x, "w": w}, outputs={"y": np.zeros(1)}
            )
            np.testing.assert_array_equal(got_w["y"], ref_w["y"])

        # 2. Sum under condition on non-distributed array (statement + ternary,
        #    both true and false branches!).
        for knl in (_k_sum_cond_stmt, _k_sum_cond_expr):
            d_c = Schedule(knl).distribute_mpi(
                axis=0,
                halo=0,
                reduce_op="sum",
                distributed_inputs=("x",),
                strict_soundness=True,
            )
            for flag_val in (1.0, -1.0):
                flag = np.array([flag_val, 0.0, 0.0, 0.0])
                ref_c, _ = d_c.run_global_loopback(
                    1, inputs={"x": x, "flag": flag}, outputs={"y": np.zeros(1)}
                )
                for ranks in (2, 4):
                    got_c, _ = d_c.run_global_loopback(
                        ranks,
                        inputs={"x": x, "flag": flag},
                        outputs={"y": np.zeros(1)},
                    )
                    np.testing.assert_array_equal(got_c["y"], ref_c["y"])
