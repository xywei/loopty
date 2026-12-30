# SPDX-License-Identifier: MIT
"""Soundness regression tests for MPI reduce_op, contracts, and extent bounds.

Covers:
1. MPI ``reduce_op`` homomorphism verification (#1074):
   - Non-homomorphic outer transforms (``5 + sum``, ``sqrt(sum)``, ``sum * sum``,
     ``sum + max``, ``sum / n``, constant RHS, mismatched ``reduce_op``, nested
     divided reductions, non-divided reductions, and multi-statement post-ops)
     are refuted with ``MPIPartitionError`` and ``Status.REFUTED``.
   - Genuine homomorphic reductions (direct ``sum``/``max``/``min``, linear
     scaling ``c * sum``, ``-sum``, ``sum / c``, ``sum + sum``, ``sum - sum``,
     and 2-D dot-product reductions) are accepted and rank-invariant on 1, 2,
     and 4 ranks.
2. ``DisjointWriteContract`` witness obligation matching (#1076):
   - Unrelated Lean-proved theorems (e.g. ``n + 1 > n``, arithmetic tautologies,
     binder-name spoofing) are never stamped ``"Lean-proved"``.
   - Certified witnesses referencing the wrong index array / buffer (e.g. ``q``
     when the loop scatters via ``p`` into ``y``) are refused by both
     ``parallelize_disjoint`` and ``schedule_dynamic``.
   - Genuine matching Lean-certified disjoint-write witnesses preserve
     ``"Lean-proved"``.
3. Non-negative parameter array extents in ISL / Lean counterexample search:
   - Declared compound extents such as ``Fin[n - m]`` constrain ``n - m >= 0``
     in the parameter domain so counterexamples always have valid non-negative
     array shapes (e.g. ``n == m`` with empty ``tail``, never ``n < m``).
"""

from __future__ import annotations

from pathlib import Path

import lanky
import numpy as np
import pytest
from lanky.ledger import Status

from loopty import (
    Arr,
    Fin,
    Real,
    Schedule,
    dims,
    kernel,
    reduce_max,
    reduce_min,
    reduce_sum,
)
from loopty.ir.lir_schedule import DisjointWriteContract, LIRTransformError
from loopty.math import sqrt
from loopty.pipeline.mpi import MPIPartitionError
from loopty.pipeline.mpi_nd import CartesianProcessGrid, DomainDecompositionND
from loopty.verify.decided import basis_of
from loopty.verify.mpi_halo import check_mpi_halo_soundness

n, m, nx, ny = dims("n m nx ny")


# ---------------------------------------------------------------------------
# 1. MPI distribute_mpi reduce_op homomorphism soundness (#1074)
# ---------------------------------------------------------------------------


@kernel
def _reduce_offset(x: Arr[Fin[n], Real], y: Arr[Fin[1], Real]):
    y[0] = 5 + reduce_sum(x[i] for i in x.dom)


@kernel
def _reduce_sub_const(x: Arr[Fin[n], Real], y: Arr[Fin[1], Real]):
    y[0] = 5 - reduce_sum(x[i] for i in x.dom)


@kernel
def _reduce_norm(x: Arr[Fin[n], Real], y: Arr[Fin[1], Real]):
    y[0] = sqrt(reduce_sum(x[i] * x[i] for i in x.dom))


@kernel
def _reduce_total(x: Arr[Fin[n], Real], y: Arr[Fin[1], Real]):
    y[0] = reduce_sum(x[i] for i in x.dom)


@kernel
def _reduce_sum_sq(x: Arr[Fin[n], Real], y: Arr[Fin[1], Real]):
    y[0] = reduce_sum(x[i] for i in x.dom) * reduce_sum(x[i] for i in x.dom)


@kernel
def _reduce_sum_plus_max(x: Arr[Fin[n], Real], y: Arr[Fin[1], Real]):
    if x.dom.size > 0:
        y[0] = reduce_sum(x[i] for i in x.dom) + reduce_max(x[i] for i in x.dom)


@kernel
def _reduce_mean(x: Arr[Fin[n], Real], y: Arr[Fin[1], Real]):
    if x.dom.size > 0:
        y[0] = reduce_sum(x[i] for i in x.dom) / x.dom.size


@kernel
def _reduce_nested_divided(x: Arr[Fin[n], Real], y: Arr[Fin[1], Real]):
    y[0] = reduce_sum(x[i] * reduce_sum(x[j] for j in x.dom) for i in x.dom)


@kernel
def _reduce_const_rhs(x: Arr[Fin[n], Real], y: Arr[Fin[1], Real]):
    y[0] = 5.0 + 0.0 * reduce_sum(x[i] for i in x.dom)


@kernel
def _reduce_non_divided_axis(
    x: Arr[Fin[n], Real], c: Arr[Fin[4], Real], y: Arr[Fin[1], Real]
):
    y[0] = reduce_sum(c[k] for k in c.dom) + 0.0 * x[0]


@kernel
def _reduce_two_stmt_post_add(x: Arr[Fin[n], Real], y: Arr[Fin[1], Real]):
    y[0] = reduce_sum(x[i] for i in x.dom)
    y[0] = y[0] + 5.0


@kernel
def _reduce_scaled(x: Arr[Fin[n], Real], y: Arr[Fin[1], Real]):
    y[0] = 5.0 * reduce_sum(x[i] for i in x.dom)


@kernel
def _reduce_negated(x: Arr[Fin[n], Real], y: Arr[Fin[1], Real]):
    y[0] = -reduce_sum(x[i] for i in x.dom)


@kernel
def _reduce_div_const(x: Arr[Fin[n], Real], y: Arr[Fin[1], Real]):
    y[0] = reduce_sum(x[i] for i in x.dom) / 2.0


@kernel
def _reduce_linear_combo(
    x: Arr[Fin[n], Real], z: Arr[Fin[n], Real], y: Arr[Fin[1], Real]
):
    y[0] = 2.0 * reduce_sum(x[i] for i in x.dom) - reduce_sum(z[i] for i in z.dom)


@kernel
def _reduce_max_guarded(x: Arr[Fin[n], Real], y: Arr[Fin[1], Real]):
    if x.dom.size > 0:
        y[0] = reduce_max(x[i] for i in x.dom)


@kernel
def _reduce_min_guarded(x: Arr[Fin[n], Real], y: Arr[Fin[1], Real]):
    if x.dom.size > 0:
        y[0] = reduce_min(x[i] for i in x.dom)


@kernel
def _reduce_2d_offset(
    a: Arr[Fin[nx], Fin[ny], Real],
    b: Arr[Fin[nx], Fin[ny], Real],
    out: Arr[Fin[1], Real],
):
    out[0] = 5.0 + reduce_sum(a[i, j] * b[i, j] for i in Fin[nx] for j in Fin[ny])


@kernel
def _reduce_2d_dot(
    a: Arr[Fin[nx], Fin[ny], Real],
    b: Arr[Fin[nx], Fin[ny], Real],
    out: Arr[Fin[1], Real],
):
    out[0] = reduce_sum(a[i, j] * b[i, j] for i in Fin[nx] for j in Fin[ny])


class TestMPIReduceOpHomomorphism:
    """Non-homomorphic reduce_op wrappers and mismatched ops are refuted."""

    @pytest.mark.parametrize(
        ("knl", "op"),
        [
            (_reduce_offset, "sum"),
            (_reduce_sub_const, "sum"),
            (_reduce_norm, "sum"),
            (_reduce_total, "max"),
            (_reduce_total, "min"),
            (_reduce_total, "prod"),
            (_reduce_sum_sq, "sum"),
            (_reduce_sum_plus_max, "sum"),
            (_reduce_sum_plus_max, "max"),
            (_reduce_mean, "sum"),
            (_reduce_nested_divided, "sum"),
            (_reduce_const_rhs, "sum"),
            (_reduce_non_divided_axis, "sum"),
            (_reduce_two_stmt_post_add, "sum"),
            (_reduce_max_guarded, "sum"),
            (_reduce_min_guarded, "max"),
        ],
    )
    def test_non_homomorphic_and_mismatched_reduce_op_refused(
        self, knl, op: str
    ) -> None:
        sched = Schedule(knl)
        res = check_mpi_halo_soundness(
            sched,
            axes=(0,),
            halos=((0, 0),),
            periodics=(False,),
            reduce_op=op,
            owner=knl.__name__,
        )
        assert res is not None
        assert res.is_refuted
        assert res.primary_fact.status == Status.REFUTED

        with pytest.raises(MPIPartitionError):
            sched.distribute_mpi(axis=0, halo=0, reduce_op=op)

    def test_2d_nd_non_homomorphic_and_mismatched_refused(self) -> None:
        grid = CartesianProcessGrid((2, 2))
        decomp = DomainDecompositionND((8, 8), grid, halo=0)

        with pytest.raises(MPIPartitionError):
            decomp.verify_partition_nd(
                schedule=Schedule(_reduce_2d_offset), reduce_op="sum"
            )
        with pytest.raises(MPIPartitionError):
            decomp.verify_partition_nd(
                schedule=Schedule(_reduce_2d_dot), reduce_op="max"
            )

    @pytest.mark.parametrize(
        ("knl", "op"),
        [
            (_reduce_total, "sum"),
            (_reduce_scaled, "sum"),
            (_reduce_negated, "sum"),
            (_reduce_div_const, "sum"),
            (_reduce_max_guarded, "max"),
            (_reduce_min_guarded, "min"),
        ],
    )
    def test_homomorphic_reductions_accepted_and_rank_invariant(
        self, knl, op: str
    ) -> None:
        x = np.arange(1.0, 13.0)
        dsched = Schedule(knl).distribute_mpi(axis=0, halo=0, reduce_op=op)
        ref, _ = dsched.run_global_loopback(
            1, inputs={"x": x}, outputs={"y": np.zeros(1)}
        )
        for ranks in (2, 4):
            out, _ = dsched.run_global_loopback(
                ranks, inputs={"x": x}, outputs={"y": np.zeros(1)}
            )
            np.testing.assert_allclose(out["y"], ref["y"], rtol=1e-13, atol=1e-13)

    def test_linear_combination_of_sums_rank_invariant(self) -> None:
        x = np.arange(1.0, 13.0)
        z = np.arange(10.0, 22.0)
        dsched = Schedule(_reduce_linear_combo).distribute_mpi(
            axis=0, halo=0, reduce_op="sum"
        )
        ref, _ = dsched.run_global_loopback(
            1, inputs={"x": x, "z": z}, outputs={"y": np.zeros(1)}
        )
        for ranks in (2, 4):
            out, _ = dsched.run_global_loopback(
                ranks, inputs={"x": x, "z": z}, outputs={"y": np.zeros(1)}
            )
            np.testing.assert_allclose(out["y"], ref["y"], rtol=1e-13, atol=1e-13)


# ---------------------------------------------------------------------------
# 2. DisjointWriteContract witness obligation matching (#1076)
# ---------------------------------------------------------------------------


@kernel(non_polyhedral=True)
def _scatter(p: Arr[Fin[n], Fin[n]], x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    for i in x.dom:
        y[p[i]] = x[i]


class TestDisjointWriteContractWitnessMatching:
    """Unrelated or mismatched Lean witnesses never stamp ``'Lean-proved'``."""

    @pytest.mark.parametrize(
        "statement",
        [
            "n : Nat |- n + 1 > n",
            "i : Nat |- i + 1 > i",
            "disjoint : Nat |- disjoint + 1 > disjoint",
            "i : Nat, j : Nat |- i != j -> i + 1 != j + 1",
            "n : Nat |- n >= 0",
        ],
    )
    def test_unrelated_lean_theorem_never_stamps_lean_proved(
        self, statement: str
    ) -> None:
        unrelated = lanky.Fact(
            id="claim:unrelated:one",
            kind="claim",
            statement=statement,
            status=Status.PROVED,
            decided_by="lean",
        )
        contract = DisjointWriteContract("i", ("y",), witness=unrelated)
        assert contract.evidence == "Lanky-contract"
        assert contract.evidence != "Lean-proved"

        s = Schedule(_scatter).optimize_lir().parallelize_disjoint(
            "i", contract=contract
        )
        assert "Lean-proved" not in [h.evidence for h in s._lir_schedule.history]
        built = s.compile()
        assert "Lean-proved" not in built.evidence
        assert "Lanky-contract" in built.evidence

        # Explicitly forcing evidence="Lean-proved" or "ISL-decided" is refused.
        with pytest.raises(LIRTransformError, match="disjoint-write"):
            DisjointWriteContract(
                "i", ("y",), witness=unrelated, evidence="Lean-proved"
            )
        with pytest.raises(LIRTransformError, match="disjoint-write"):
            DisjointWriteContract(
                "i", ("y",), witness=unrelated, evidence="ISL-decided"
            )

    def test_unrelated_claim_file_never_stamps_lean_proved(
        self, tmp_path: Path
    ) -> None:
        claim_file = tmp_path / "unrelated_claim.py"
        claim_file.write_text(
            "from __future__ import annotations\n"
            "from lanky import Nat, claim\n\n"
            "@claim\n"
            "def one(n: Nat) -> n + 1 > n: ...\n",
            encoding="utf-8",
        )
        facts = lanky.check(str(claim_file))
        fact = [f for f in facts if "n" in f.statement][0]
        contract = DisjointWriteContract("i", ("y",), witness=fact)
        assert contract.evidence == "Lanky-contract"

        s = Schedule(_scatter).optimize_lir().parallelize_disjoint(
            "i", contract=contract
        )
        assert "Lean-proved" not in [h.evidence for h in s._lir_schedule.history]
        assert "Lean-proved" not in s.compile().evidence

    def test_mismatched_index_array_certified_witness_refused(self) -> None:
        # Proves injectivity of `q`, NOT `p` (nor buffer `y`).
        wrong_array_fact = lanky.Fact(
            id="claim:q_inj",
            kind="disjoint-writes",
            statement="forall i != j, q[i] != q[j]",
            status=Status.CERTIFIED,
            decided_by="lean4",
        )
        c_wrong = DisjointWriteContract("i", ("y",), witness=wrong_array_fact)

        with pytest.raises(LIRTransformError, match="does not match"):
            Schedule(_scatter).optimize_lir().parallelize_disjoint(
                "i", contract=c_wrong
            )
        with pytest.raises(LIRTransformError, match="does not match"):
            Schedule(_scatter).optimize_lir().schedule_dynamic(
                "i", policy="guided", contract=c_wrong
            )

    @pytest.mark.parametrize(
        "statement",
        [
            "forall i != j, p[i] != p[j]",
            "Function.Injective p",
            "disjoint writes to y across i",
        ],
    )
    def test_matching_certified_witness_keeps_lean_proved(
        self, statement: str
    ) -> None:
        matching_fact = lanky.Fact(
            id="claim:p_inj",
            kind="disjoint-writes",
            statement=statement,
            status=Status.CERTIFIED,
            decided_by="lean4",
        )
        c_ok = DisjointWriteContract("i", ("y",), witness=matching_fact)
        assert c_ok.evidence == "Lean-proved"

        s_par = Schedule(_scatter).optimize_lir().parallelize_disjoint(
            "i", contract=c_ok
        )
        assert "Lean-proved" in [h.evidence for h in s_par._lir_schedule.history]
        assert "Lean-proved" in s_par.compile().evidence

        s_dyn = Schedule(_scatter).optimize_lir().schedule_dynamic(
            "i", policy="guided", contract=c_ok
        )
        assert "Lean-proved" in [h.evidence for h in s_dyn._lir_schedule.history]


# ---------------------------------------------------------------------------
# 3. Extent non-negativity constraints in counterexample search
# ---------------------------------------------------------------------------


@kernel
def _head_only(
    x: Arr[Fin[n], Real], tail: Arr[Fin[n - m], Real], out: Arr[Fin[m], Real]
):
    for i in out.dom:
        out[i] = x[i]


@kernel
def _head_and_tail(
    x: Arr[Fin[n], Real], tail: Arr[Fin[n - m], Real], out: Arr[Fin[m], Real]
):
    for i in out.dom:
        out[i] = x[i] + tail[0]


@kernel
def _tail_only(tail: Arr[Fin[n - m], Real], out: Arr[Fin[1], Real]):
    out[0] = tail[0]


@kernel
def _neg_offset_extent(
    a: Arr[Fin[n - 1], Real], x: Arr[Fin[n], Real], out: Arr[Fin[1], Real]
):
    out[0] = x[0] + a[0]


class TestExtentNonNegativityConstraints:
    """Declared array extents ``Fin[e]`` constrain ``e >= 0`` in ISL & Lean."""

    def test_head_x_access_proved_from_tail_extent_nonneg(self) -> None:
        # tail: Arr[Fin[n - m], Real] implies n - m >= 0, hence 0 <= i < m <= n.
        basis = basis_of(Schedule(_head_only))
        assert basis.open == ()

    def test_head_and_tail_counterexample_has_nonnegative_array_lengths(self) -> None:
        basis = basis_of(Schedule(_head_and_tail))
        open_facts = basis.open
        # x[i] is proved; only tail[0] is refuted (when n == m, tail has len 0).
        assert len(open_facts) == 1
        fact = open_facts[0]
        assert "tail[0]" in fact.id
        assert fact.outcome.value == "refuted"
        params = fact.provenance.get("witness_params") or {}
        assert params, f"expected counterexample parameters in {fact.provenance}"
        assert params["n"] >= 0
        assert params["m"] >= 0
        assert params["n"] - params["m"] >= 0, (
            f"counterexample has negative-length array tail: {params}"
        )
        assert params["n"] == params["m"] and params["m"] >= 1

        # Compilation still refuses the genuinely OOB tail[0] access.
        with pytest.raises(ValueError, match="out-of-bounds"):
            Schedule(_head_and_tail).compile()
        with pytest.raises(ValueError, match="out-of-bounds"):
            Schedule(_head_and_tail).compile_c()

    def test_tail_only_counterexample_has_nonnegative_extent(self) -> None:
        basis = basis_of(Schedule(_tail_only))
        assert len(basis.open) == 1
        fact = basis.open[0]
        params = fact.provenance.get("witness_params") or {}
        assert params["n"] >= 0
        assert params["m"] >= 0
        assert params["n"] - params["m"] >= 0

    def test_neg_offset_proves_x0_and_gives_valid_counterexample_for_a0(self) -> None:
        # a: Arr[Fin[n - 1], Real] implies n >= 1, so x[0] is proved in bounds
        # and a[0] is refuted at n == 1 (length 0), never n == 0 (length -1).
        basis = basis_of(Schedule(_neg_offset_extent))
        assert len(basis.open) == 1
        fact = basis.open[0]
        assert "a[0]" in fact.id
        params = fact.provenance.get("witness_params") or {}
        assert params["n"] >= 1
        assert params["n"] - 1 >= 0

    def test_lean_obligation_includes_extent_nonneg_hypothesis(self) -> None:
        from lanky.terms import render

        from loopty.verify.obligations.claim import Claim

        claim = Claim(_head_only.term)
        # Close a simple goal referencing n and m; claim should include n - m >= 0.
        from lanky.terms import Comparison, Var

        closed = claim.close(Comparison(Var("m"), "<=", Var("n")))
        rendered = render(closed)
        assert "n - m" in rendered or "n + -1*m" in rendered or "n + -m" in rendered
