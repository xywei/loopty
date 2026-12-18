"""Audited Lean 4 + Mathlib tactic proofs for :mod:`loopty.stdlib.attention`.

Kept isolated with zero heavy imports so :class:`loopty.plugin.AttentionLemmaLibrary`
can serve proofs to ``lanky``'s ``LemmaLibrary`` hook without pulling in ``loopty``
core, ``loopy``, or ``lanky`` at module import time.

Every script is written against the integer reading of ``lanky.lean`` (a ``Nat`` is
an ``Int`` with ``0 ≤ n``, a sum over ``Fin[n]`` is over ``Finset.Ico (0 : ℤ) n``)
and passes ``lanky.audit.screen(proof, library=True)`` with zero violations.
"""

from __future__ import annotations

__all__ = ["MODULE", "PROOFS"]

#: The module whose claims this table proves.
MODULE = "loopty.stdlib.attention"

#: Audited Lean 4 + Mathlib tactic scripts keyed by claim name.
PROOFS: dict[str, str] = {
    "merged_state": (
        "have parts : ∀ f : ℤ → ℝ, "
        "(∑ j ∈ Finset.Ico (0 : ℤ) n with start ≤ j ∧ j < «end», f j)\n"
        "    = (∑ j ∈ Finset.Ico (0 : ℤ) n with start ≤ j ∧ j < middle, f j)\n"
        "      + ∑ j ∈ Finset.Ico (0 : ℤ) n with middle ≤ j ∧ j < «end», f j := by\n"
        "  intro f\n"
        "  rw [← Finset.sum_union]\n"
        "  · apply Finset.sum_congr _ (fun _ _ => rfl)\n"
        "    ext j\n"
        "    simp only [Finset.mem_union, Finset.mem_filter, Finset.mem_Ico]\n"
        "    omega\n"
        "  · rw [Finset.disjoint_filter]\n"
        "    intro j _ a b\n"
        "    omega\n"
        "have moved : ∀ (p q : ℝ) (f : ℤ → ℝ) (A : Finset ℤ),\n"
        "    Real.exp (p - q) * (∑ j ∈ A, Real.exp (s j - p) * f j)\n"
        "      = ∑ j ∈ A, Real.exp (s j - q) * f j := by\n"
        "  intro p q f A\n"
        "  rw [Finset.mul_sum]\n"
        "  refine Finset.sum_congr rfl (fun j _ => ?_)\n"
        "  rw [← mul_assoc, ← Real.exp_add]\n"
        "  congr 2\n"
        "  ring\n"
        "have moved_one : ∀ (p q : ℝ) (A : Finset ℤ),\n"
        "    Real.exp (p - q) * (∑ j ∈ A, Real.exp (s j - p)) = "
        "∑ j ∈ A, Real.exp (s j - q) := by\n"
        "  intro p q A\n"
        "  have := moved p q (fun _ => 1) A\n"
        "  simpa only [mul_one] using this\n"
        "constructor\n"
        "· rw [‹l1 = _›, ‹l2 = _›, moved_one, moved_one, parts]\n"
        "· rw [‹O1 = _›, ‹O2 = _›, moved, moved, parts]"
    ),
    "merge_is_associative": (
        "have e : ∀ a b c : ℝ, "
        "Real.exp (b - c) * Real.exp (a - b) = Real.exp (a - c) := by\n"
        "  intro a b c\n"
        "  rw [← Real.exp_add]\n"
        "  congr 1\n"
        "  ring\n"
        "refine ⟨⟨rfl, ?_⟩, ?_⟩ <;>\n"
        "  simp only [mul_add, ← mul_assoc, e] <;> ring"
    ),
    "merge_is_commutative": "refine ⟨⟨rfl, ?_⟩, ?_⟩ <;> ring",
    "merge_with_nothing": "refine ⟨⟨rfl, ?_⟩, ?_⟩ <;> simp",
    "merged_parts": (
        "rw [Finset.mul_sum]\n"
        "refine Finset.sum_congr rfl (fun k held => ?_)\n"
        "rw [Finset.mem_Ico] at held\n"
        "have scaled : kept k = Real.exp ((-1) * peak k) * total k := by\n"
        "  apply_assumption <;> omega\n"
        "rw [scaled, ← mul_assoc, ← Real.exp_add]\n"
        "congr 2\n"
        "ring"
    ),
    "sink_merge": (
        "have parts : ∀ f : ℤ → ℝ, "
        "(∑ j ∈ Finset.Ico (0 : ℤ) n with start ≤ j ∧ j < «end», f j)\n"
        "    = (∑ j ∈ Finset.Ico (0 : ℤ) n with start ≤ j ∧ j < middle, f j)\n"
        "      + ∑ j ∈ Finset.Ico (0 : ℤ) n with middle ≤ j ∧ j < «end», f j := by\n"
        "  intro f\n"
        "  rw [← Finset.sum_union]\n"
        "  · apply Finset.sum_congr _ (fun _ _ => rfl)\n"
        "    ext j\n"
        "    simp only [Finset.mem_union, Finset.mem_filter, Finset.mem_Ico]\n"
        "    omega\n"
        "  · rw [Finset.disjoint_filter]\n"
        "    intro j _ a b\n"
        "    omega\n"
        "have moved : ∀ (p q : ℝ) (f : ℤ → ℝ) (A : Finset ℤ),\n"
        "    Real.exp (p - q) * (∑ j ∈ A, Real.exp (s j - p) * f j)\n"
        "      = ∑ j ∈ A, Real.exp (s j - q) * f j := by\n"
        "  intro p q f A\n"
        "  rw [Finset.mul_sum]\n"
        "  refine Finset.sum_congr rfl (fun j _ => ?_)\n"
        "  rw [← mul_assoc, ← Real.exp_add]\n"
        "  congr 2\n"
        "  ring\n"
        "have moved_one : ∀ (p q : ℝ) (A : Finset ℤ),\n"
        "    Real.exp (p - q) * (∑ j ∈ A, Real.exp (s j - p)) = "
        "∑ j ∈ A, Real.exp (s j - q) := by\n"
        "  intro p q A\n"
        "  have := moved p q (fun _ => 1) A\n"
        "  simpa only [mul_one] using this\n"
        "have moved_sink : "
        "Real.exp (m1 - m) * Real.exp (z - m1) = Real.exp (z - m) := by\n"
        "  rw [← Real.exp_add]\n"
        "  congr 1\n"
        "  ring\n"
        "constructor\n"
        "· rw [‹l1 = _›, ‹l2 = _›, mul_add, moved_sink, moved_one, moved_one, parts]\n"
        "  ring\n"
        "· rw [‹O1 = _›, ‹O2 = _›, moved, moved, parts]"
    ),
}
