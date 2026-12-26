import Certificate

/-!
Storage remapping for every size: contracting a scratch array or renaming/privatizing storage.

`Certificate.lean` checks a reordering of instances. Here the two programs have the exact
same control flow and run the exact same operations at every instance, differing only in
which arrays or cells some accesses touch (for example, `contract` mapping `y[i]` to
`y[i % 2]` or `y[0]`, or `rename` expanding a scratch row along a loop or splitting
disjoint write groups into fresh arrays).

`RemapCert.obligations` turns the certificate into linear statements about integers with
the sizes left open: every read of a remapped array either reads initial memory (with no
prior write in either program) or names an earlier write that wrote both the old and new
cells with no intervening clobber in either program; and every write moved out of a
caller-visible array is overwritten later by an unmoved write. `RemapCert.same_memory`
proves that these are enough.
-/

namespace Loopty

deriving instance DecidableEq for Cond
deriving instance Inhabited for Cell

/-! ## Lockstep control flow and expression shape -/

/-- Two expressions have the exact same operations, literals and index expressions,
    differing only in the memory accesses they read. -/
def Expr.sameShape : Expr Access Ix → Expr Access Ix → Bool
  | .read _, .read _ => true
  | .index i, .index j => i == j
  | .lit s, .lit t => s == t
  | .un o a, .un p b => o == p && a.sameShape b
  | .bin o a b, .bin p c d => o == p && a.sameShape c && b.sameShape d
  | .tern o a b c, .tern p d f g => o == p && a.sameShape d && b.sameShape f && c.sameShape g
  | _, _ => false

theorem Expr.sameShape_reads_length {a b : Expr Access Ix} (h : a.sameShape b = true) :
    a.reads.length = b.reads.length := by
  induction a generalizing b with
  | read _ => cases b <;> simp [Expr.sameShape, Expr.reads] at h ⊢
  | index _ => cases b <;> simp [Expr.sameShape, Expr.reads] at h ⊢
  | lit _ => cases b <;> simp [Expr.sameShape, Expr.reads] at h ⊢
  | un o a ih =>
    cases b with
    | un p b' =>
      simp only [Expr.sameShape, Bool.and_eq_true] at h
      simp only [Expr.reads]
      exact ih h.2
    | _ => simp [Expr.sameShape] at h
  | bin o a b iha ihb =>
    cases b <;> simp [Expr.sameShape] at h
    simp [Expr.reads, iha h.1.2, ihb h.2]
  | tern o a b c iha ihb ihc =>
    cases b <;> simp [Expr.sameShape] at h
    simp [Expr.reads, iha h.1.1.2, ihb h.1.2, ihc h.2]

theorem Expr.sameShape_eval {V : Type} (I : Interp V) (e : Env) (m₁ m₂ : Mem V)
    {a b : Expr Access Ix} (h : a.sameShape b = true)
    (hr : ∀ n, n < a.reads.length →
      m₁ ((a.reads.getD n default).eval e) = m₂ ((b.reads.getD n default).eval e)) :
    (a.map (·.eval e) (·.eval e)).eval I m₁ = (b.map (·.eval e) (·.eval e)).eval I m₂ := by
  induction a generalizing b with
  | read r =>
    cases b with
    | read r' =>
      have h0 := hr 0 (by simp [Expr.reads])
      simpa [Expr.reads, Expr.map, Expr.eval] using h0
    | _ => simp [Expr.sameShape] at h
  | index i =>
    cases b with
    | index j =>
      simp only [Expr.sameShape, beq_iff_eq] at h
      subst h; rfl
    | _ => simp [Expr.sameShape] at h
  | lit s =>
    cases b with
    | lit t =>
      simp only [Expr.sameShape, beq_iff_eq] at h
      subst h; rfl
    | _ => simp [Expr.sameShape] at h
  | un o a ih =>
    cases b with
    | un p b =>
      simp only [Expr.sameShape, Bool.and_eq_true, beq_iff_eq] at h
      rw [h.1]
      simp only [Expr.map, Expr.eval]
      exact congrArg (I.un p) (ih h.2 hr)
    | _ => simp [Expr.sameShape] at h
  | bin o a b iha ihb =>
    cases b with
    | bin p c d =>
      simp only [Expr.sameShape, Bool.and_eq_true, beq_iff_eq] at h
      have hlen : a.reads.length = c.reads.length := Expr.sameShape_reads_length h.1.2
      rw [h.1.1]
      simp only [Expr.map, Expr.eval]
      have h1 : (a.map (·.eval e) (·.eval e)).eval I m₁ = (c.map (·.eval e) (·.eval e)).eval I m₂ := by
        apply iha h.1.2
        intro n hn
        have h' := hr n (by simp [Expr.reads]; omega)
        simp only [Expr.reads, List.getD_eq_getElem?_getD,
          List.getElem?_append_left hn, List.getElem?_append_left (hlen ▸ hn)] at h'
        simpa [List.getD_eq_getElem?_getD] using h'
      have h2 : (b.map (·.eval e) (·.eval e)).eval I m₁ = (d.map (·.eval e) (·.eval e)).eval I m₂ := by
        apply ihb h.2
        intro n hn
        have h' := hr (a.reads.length + n) (by simp [Expr.reads]; omega)
        have hge : a.reads.length ≤ a.reads.length + n := Nat.le_add_right _ _
        have hge' : c.reads.length ≤ a.reads.length + n := hlen ▸ hge
        simp only [Expr.reads, List.getD_eq_getElem?_getD] at h' ⊢
        rw [List.getElem?_append_right hge, List.getElem?_append_right hge', ← hlen,
          Nat.add_sub_cancel_left] at h'
        exact h'
      rw [h1, h2]
    | _ => simp [Expr.sameShape] at h
  | tern o a b c iha ihb ihc =>
    cases b with
    | tern p d f g =>
      simp only [Expr.sameShape, Bool.and_eq_true, beq_iff_eq] at h
      have hlen1 : a.reads.length = d.reads.length := Expr.sameShape_reads_length h.1.1.2
      have hlen2 : b.reads.length = f.reads.length := Expr.sameShape_reads_length h.1.2
      rw [h.1.1.1]
      simp only [Expr.map, Expr.eval]
      have h1 : (a.map (·.eval e) (·.eval e)).eval I m₁ = (d.map (·.eval e) (·.eval e)).eval I m₂ := by
        apply iha h.1.1.2
        intro n hn
        have h' := hr n (by simp [Expr.reads]; omega)
        have hn1 : n < (a.reads ++ b.reads).length := by simp; omega
        have hn2 : n < (d.reads ++ f.reads).length := by simp; omega
        simp only [Expr.reads, List.getD_eq_getElem?_getD,
          List.getElem?_append_left hn1, List.getElem?_append_left hn2,
          List.getElem?_append_left hn, List.getElem?_append_left (hlen1 ▸ hn)] at h'
        simpa [List.getD_eq_getElem?_getD] using h'
      have h2 : (b.map (·.eval e) (·.eval e)).eval I m₁ = (f.map (·.eval e) (·.eval e)).eval I m₂ := by
        apply ihb h.1.2
        intro n hn
        have h' := hr (a.reads.length + n) (by simp [Expr.reads]; omega)
        have hn1 : a.reads.length + n < (a.reads ++ b.reads).length := by simp; omega
        have hn2 : a.reads.length + n < (d.reads ++ f.reads).length := by simp; omega
        have hge1 : a.reads.length ≤ a.reads.length + n := Nat.le_add_right _ _
        have hge2 : d.reads.length ≤ a.reads.length + n := hlen1 ▸ hge1
        simp only [Expr.reads, List.getD_eq_getElem?_getD] at h' ⊢
        rw [List.getElem?_append_left hn1, List.getElem?_append_left hn2,
          List.getElem?_append_right hge1, List.getElem?_append_right hge2, ← hlen1,
          Nat.add_sub_cancel_left] at h'
        exact h'
      have h3 : (c.map (·.eval e) (·.eval e)).eval I m₁ = (g.map (·.eval e) (·.eval e)).eval I m₂ := by
        apply ihc h.2
        intro n hn
        have h' := hr ((a.reads ++ b.reads).length + n) (by simp [Expr.reads]; omega)
        have hlen12 : (a.reads ++ b.reads).length = (d.reads ++ f.reads).length := by
          simp [hlen1, hlen2]
        have hge1 : (a.reads ++ b.reads).length ≤ (a.reads ++ b.reads).length + n :=
          Nat.le_add_right _ _
        have hge2 : (d.reads ++ f.reads).length ≤ (a.reads ++ b.reads).length + n :=
          hlen12 ▸ hge1
        simp only [Expr.reads, List.getD_eq_getElem?_getD] at h' ⊢
        rw [List.getElem?_append_right hge1, List.getElem?_append_right hge2, ← hlen12,
          Nat.add_sub_cancel_left] at h'
        exact h'
      rw [h1, h2, h3]
    | _ => simp [Expr.sameShape] at h

/-- Two programs have identical control flow (sequences, loops, guards) and matching
    assignment shapes at every leaf, differing only in memory accesses. -/
def Code.sameControl : Code → Code → Bool
  | .skip, .skip => true
  | .seq a b, .seq a' b' => a.sameControl a' && b.sameControl b'
  | .loop p lo hi b, .loop p' lo' hi' b' =>
      p == p' && lo == lo' && hi == hi' && b.sameControl b'
  | .guard c b, .guard c' b' => c == c' && b.sameControl b'
  | .assign s, .assign t =>
      s.label == t.label && s.point == t.point && s.value.sameShape t.value
  | _, _ => false

/-- The paired trace of two programs with identical control flow. -/
def pairTrace : Code → Code → Env → List (Time × Event × Event)
  | .skip, .skip, _ => []
  | .seq a b, .seq a' b', e =>
      (pairTrace a a' e).map (fun p => (.seq 0 :: p.1, p.2)) ++
      (pairTrace b b' e).map (fun p => (.seq 1 :: p.1, p.2))
  | .loop par lo hi body, .loop _ _ _ body', e =>
      (span (lo.eval e) (hi.eval e)).flatMap fun i =>
        (pairTrace body body' (e ++ [i])).map fun p =>
          ((if par then .par i else .seq i) :: p.1, p.2)
  | .guard c body, .guard _ body', e =>
      if c.eval e then pairTrace body body' e else []
  | .assign s, .assign t, e => [([], s.event e, t.event e)]
  | _, _, _ => []

theorem pairTrace_fst {a b : Code} (h : a.sameControl b = true) (e : Env) :
    (pairTrace a b e).map (fun p => (p.1, p.2.1)) = a.trace e := by
  induction a generalizing b e with
  | skip => cases b <;> simp [Code.sameControl, pairTrace, Code.trace] at h ⊢
  | seq a₁ a₂ ih₁ ih₂ =>
    cases b with
    | seq b₁ b₂ =>
      simp only [Code.sameControl, Bool.and_eq_true] at h
      simp only [pairTrace, Code.trace, List.map_append, List.map_map, Function.comp_def]
      rw [← ih₁ h.1 e, ← ih₂ h.2 e]
      simp [List.map_map, Function.comp_def]
    | _ => simp [Code.sameControl] at h
  | loop par lo hi body ih =>
    cases b with
    | loop par' lo' hi' body' =>
      simp only [Code.sameControl, Bool.and_eq_true, beq_iff_eq] at h
      simp only [pairTrace, Code.trace, List.map_flatMap, List.map_map, Function.comp_def]
      congr 1; funext i
      rw [← ih h.2 (e ++ [i])]
      simp [List.map_map, Function.comp_def]
    | _ => simp [Code.sameControl] at h
  | guard c body ih =>
    cases b with
    | guard c' body' =>
      simp only [Code.sameControl, Bool.and_eq_true, beq_iff_eq] at h
      simp only [pairTrace, Code.trace]
      split
      · exact ih h.2 e
      · rfl
    | _ => simp [Code.sameControl] at h
  | assign s =>
    cases b with
    | assign t => rfl
    | _ => simp [Code.sameControl] at h

theorem pairTrace_snd {a b : Code} (h : a.sameControl b = true) (e : Env) :
    (pairTrace a b e).map (fun p => (p.1, p.2.2)) = b.trace e := by
  induction a generalizing b e with
  | skip => cases b <;> simp [Code.sameControl, pairTrace, Code.trace] at h ⊢
  | seq a₁ a₂ ih₁ ih₂ =>
    cases b with
    | seq b₁ b₂ =>
      simp only [Code.sameControl, Bool.and_eq_true] at h
      simp only [pairTrace, Code.trace, List.map_append, List.map_map, Function.comp_def]
      rw [← ih₁ h.1 e, ← ih₂ h.2 e]
      simp [List.map_map, Function.comp_def]
    | _ => simp [Code.sameControl] at h
  | loop par lo hi body ih =>
    cases b with
    | loop par' lo' hi' body' =>
      simp only [Code.sameControl, Bool.and_eq_true, beq_iff_eq] at h
      obtain ⟨⟨⟨rfl, rfl⟩, rfl⟩, hb⟩ := h
      simp only [pairTrace, Code.trace, List.map_flatMap, List.map_map, Function.comp_def]
      congr 1; funext i
      rw [← ih hb (e ++ [i])]
      simp [List.map_map, Function.comp_def]
    | _ => simp [Code.sameControl] at h
  | guard c body ih =>
    cases b with
    | guard c' body' =>
      simp only [Code.sameControl, Bool.and_eq_true, beq_iff_eq] at h
      obtain ⟨rfl, hb⟩ := h
      simp only [pairTrace, Code.trace]
      split
      · exact ih hb e
      · rfl
    | _ => simp [Code.sameControl] at h
  | assign s =>
    cases b with
    | assign t => rfl
    | _ => simp [Code.sameControl] at h

theorem pairTrace_earlier {a b : Code} (h : a.sameControl b = true) (e : Env) :
    (pairTrace a b e).Pairwise fun p q => earlier p.1 q.1 = true := by
  have he := a.trace_earlier e
  rw [← pairTrace_fst h e, List.pairwise_map] at he
  exact he

theorem sameControl_sites {a b : Code} (h : a.sameControl b = true) (n : Nat) :
    (a.sites n).length = (b.sites n).length ∧
    ∀ k < (a.sites n).length,
      let s := (a.sites n).getD k default
      let t := (b.sites n).getD k default
      s.depth = t.depth ∧ s.conds = t.conds ∧ s.time = t.time ∧
      s.stmt.value.sameShape t.stmt.value = true := by
  induction a generalizing b n with
  | skip =>
    cases b with
    | skip => simp [Code.sites]
    | _ => simp [Code.sameControl] at h
  | seq a₁ a₂ ih₁ ih₂ =>
    cases b with
    | seq b₁ b₂ =>
      simp only [Code.sameControl, Bool.and_eq_true] at h
      obtain ⟨hl1, hm1⟩ := ih₁ h.1 n
      obtain ⟨hl2, hm2⟩ := ih₂ h.2 n
      refine ⟨by simp [Code.sites, hl1, hl2], fun k hk => ?_⟩
      simp only [Code.sites, List.length_append, List.length_map] at hk
      by_cases hlt : k < (a₁.sites n).length
      · have h1 := hm1 k hlt
        have hlt1 : k < ((a₁.sites n).map fun (s : Site) => { s with time := .seq (.const 0) :: s.time }).length := by
          rw [List.length_map]; exact hlt
        have hlt2 : k < ((b₁.sites n).map fun (s : Site) => { s with time := .seq (.const 0) :: s.time }).length := by
          rw [List.length_map, ← hl1]; exact hlt
        simp only [Code.sites, List.getD_eq_getElem?_getD,
          List.getElem?_append_left hlt1, List.getElem?_append_left hlt2, List.getElem?_map]
        cases hget1 : (a₁.sites n)[k]? with
        | none => exact absurd (List.getElem?_eq_none_iff.mp hget1) (by omega)
        | some s1 =>
          cases hget2 : (b₁.sites n)[k]? with
          | none => exact absurd (List.getElem?_eq_none_iff.mp hget2) (by omega)
          | some s2 =>
            simp only [List.getD_eq_getElem?_getD, hget1, hget2, Option.getD_some] at h1
            simp [h1]
      · have hge : (a₁.sites n).length ≤ k := Nat.le_of_not_lt hlt
        have h2 := hm2 (k - (a₁.sites n).length) (by omega)
        have hge1 : ((a₁.sites n).map fun (s : Site) => { s with time := .seq (.const 0) :: s.time }).length ≤ k := by
          rw [List.length_map]; exact hge
        have hge2 : ((b₁.sites n).map fun (s : Site) => { s with time := .seq (.const 0) :: s.time }).length ≤ k := by
          rw [List.length_map, ← hl1]; exact hge
        simp only [Code.sites, List.getD_eq_getElem?_getD,
          List.getElem?_append_right hge1, List.getElem?_append_right hge2,
          List.length_map, hl1, List.getElem?_map]
        cases hget1 : (a₂.sites n)[k - (b₁.sites n).length]? with
        | none => exact absurd (List.getElem?_eq_none_iff.mp hget1) (by omega)
        | some s1 =>
          cases hget2 : (b₂.sites n)[k - (b₁.sites n).length]? with
          | none => exact absurd (List.getElem?_eq_none_iff.mp hget2) (by omega)
          | some s2 =>
            simp only [List.getD_eq_getElem?_getD, hl1, hget1, hget2, Option.getD_some] at h2
            simp [h2]
    | _ => simp [Code.sameControl] at h
  | loop par lo hi body ih =>
    cases b with
    | loop par' lo' hi' body' =>
      simp only [Code.sameControl, Bool.and_eq_true, beq_iff_eq] at h
      obtain ⟨⟨⟨rfl, rfl⟩, rfl⟩, hb⟩ := h
      obtain ⟨hl, hm⟩ := ih hb (n + 1)
      refine ⟨by simp [Code.sites, hl], fun k hk => ?_⟩
      simp only [Code.sites, List.length_map] at hk
      have h1 := hm k hk
      simp only [Code.sites, List.getD_eq_getElem?_getD, List.getElem?_map]
      cases hget1 : (body.sites (n + 1))[k]? with
      | none => exact absurd (List.getElem?_eq_none_iff.mp hget1) (by omega)
      | some s1 =>
        cases hget2 : (body'.sites (n + 1))[k]? with
        | none => exact absurd (List.getElem?_eq_none_iff.mp hget2) (by omega)
        | some s2 =>
          simp only [List.getD_eq_getElem?_getD, hget1, hget2, Option.getD_some] at h1
          simp [h1]
    | _ => simp [Code.sameControl] at h
  | guard c body ih =>
    cases b with
    | guard c' body' =>
      simp only [Code.sameControl, Bool.and_eq_true, beq_iff_eq] at h
      obtain ⟨rfl, hb⟩ := h
      obtain ⟨hl, hm⟩ := ih hb n
      refine ⟨by simp [Code.sites, hl], fun k hk => ?_⟩
      simp only [Code.sites, List.length_map] at hk
      have h1 := hm k hk
      simp only [Code.sites, List.getD_eq_getElem?_getD, List.getElem?_map]
      cases hget1 : (body.sites n)[k]? with
      | none => exact absurd (List.getElem?_eq_none_iff.mp hget1) (by omega)
      | some s1 =>
        cases hget2 : (body'.sites n)[k]? with
        | none => exact absurd (List.getElem?_eq_none_iff.mp hget2) (by omega)
        | some s2 =>
          simp only [List.getD_eq_getElem?_getD, hget1, hget2, Option.getD_some] at h1
          simp [h1]
    | _ => simp [Code.sameControl] at h
  | assign s =>
    cases b with
    | assign t =>
      simp only [Code.sameControl, Bool.and_eq_true, beq_iff_eq] at h
      refine ⟨by simp [Code.sites], fun k hk => ?_⟩
      simp only [Code.sites, List.length_singleton] at hk
      have hk0 : k = 0 := by omega
      subst hk0
      simp [Code.sites, h.2]
    | _ => simp [Code.sameControl] at h

theorem mem_pairTrace {a b : Code} (hc : a.sameControl b = true)
    {e : Env} (hs : a.scoped e.length = true) {p : Time × Event × Event} :
    p ∈ pairTrace a b e ↔
      ∃ k < (a.sites e.length).length, ∃ v : Env,
        let s := (a.sites e.length).getD k default
        let t := (b.sites e.length).getD k default
        v.length = s.depth ∧ (∀ c ∈ s.conds, c.eval (e ++ v) = true) ∧
        p = (s.time_at (e ++ v), s.stmt.event (e ++ v), t.stmt.event (e ++ v)) := by
  induction a generalizing b e p with
  | skip =>
    cases b with
    | skip => simp [pairTrace, Code.sites]
    | _ => simp [Code.sameControl] at hc
  | seq a₁ a₂ ih₁ ih₂ =>
    cases b with
    | seq b₁ b₂ =>
      simp only [Code.sameControl, Bool.and_eq_true] at hc
      simp only [Code.scoped, Bool.and_eq_true] at hs
      have hlen := (sameControl_sites hc.1 e.length).1
      simp only [pairTrace, List.mem_append, List.mem_map]
      constructor
      · rintro (⟨q, hq, rfl⟩ | ⟨q, hq, rfl⟩)
        · obtain ⟨k, hk, v, hv, hcond, rfl⟩ := (ih₁ hc.1 hs.1).mp hq
          refine ⟨k, by simp [Code.sites]; omega, v, ?_⟩
          have hlt1 : k < ((a₁.sites e.length).map fun (s : Site) => { s with time := .seq (.const 0) :: s.time }).length := by
            rw [List.length_map]; exact hk
          have hlt2 : k < ((b₁.sites e.length).map fun (s : Site) => { s with time := .seq (.const 0) :: s.time }).length := by
            rw [List.length_map, ← hlen]; exact hk
          have hg1 : ((Code.seq a₁ a₂).sites e.length).getD k default
              = { (a₁.sites e.length).getD k default with
                  time := .seq (.const 0) :: ((a₁.sites e.length).getD k default).time } := by
            simp only [Code.sites, List.getD_eq_getElem?_getD, List.getElem?_append_left hlt1,
              List.getElem?_map, List.getElem?_eq_getElem hk, Option.map_some, Option.getD_some]
          have hg2 : ((Code.seq b₁ b₂).sites e.length).getD k default
              = { (b₁.sites e.length).getD k default with
                  time := .seq (.const 0) :: ((b₁.sites e.length).getD k default).time } := by
            simp only [Code.sites, List.getD_eq_getElem?_getD, List.getElem?_append_left hlt2,
              List.getElem?_map, List.getElem?_eq_getElem (hlen ▸ hk), Option.map_some, Option.getD_some]
          rw [hg1, hg2]
          exact ⟨hv, hcond, rfl⟩
        · obtain ⟨k, hk, v, hv, hcond, rfl⟩ := (ih₂ hc.2 hs.2).mp hq
          refine ⟨(a₁.sites e.length).length + k, by simp [Code.sites]; omega, v, ?_⟩
          have hge1 : ((a₁.sites e.length).map fun (s : Site) => { s with time := .seq (.const 0) :: s.time }).length ≤ (a₁.sites e.length).length + k := by
            rw [List.length_map]; exact Nat.le_add_right _ _
          have hge2 : ((b₁.sites e.length).map fun (s : Site) => { s with time := .seq (.const 0) :: s.time }).length ≤ (a₁.sites e.length).length + k := by
            rw [List.length_map, ← hlen]; exact Nat.le_add_right _ _
          have hg1 : ((Code.seq a₁ a₂).sites e.length).getD ((a₁.sites e.length).length + k) default
              = { (a₂.sites e.length).getD k default with
                  time := .seq (.const 1) :: ((a₂.sites e.length).getD k default).time } := by
            simp only [Code.sites, List.getD_eq_getElem?_getD,
              List.getElem?_append_right hge1, List.length_map, Nat.add_sub_cancel_left,
              List.getElem?_map, List.getElem?_eq_getElem hk, Option.map_some, Option.getD_some]
          have hg2 : ((Code.seq b₁ b₂).sites e.length).getD ((a₁.sites e.length).length + k) default
              = { (b₂.sites e.length).getD k default with
                  time := .seq (.const 1) :: ((b₂.sites e.length).getD k default).time } := by
            have hk' : k < (b₂.sites e.length).length := (sameControl_sites hc.2 e.length).1 ▸ hk
            simp only [Code.sites, List.getD_eq_getElem?_getD]
            rw [List.getElem?_append_right hge2]
            simp only [List.length_map, ← hlen, Nat.add_sub_cancel_left,
              List.getElem?_map, List.getElem?_eq_getElem hk', Option.map_some, Option.getD_some]
          rw [hg1, hg2]
          exact ⟨hv, hcond, rfl⟩
      · rintro ⟨k, hk, v, hv, hcond, rfl⟩
        simp only [Code.sites, List.length_append, List.length_map] at hk
        by_cases hlt : k < (a₁.sites e.length).length
        · have hlt1 : k < ((a₁.sites e.length).map fun (s : Site) => { s with time := .seq (.const 0) :: s.time }).length := by
            rw [List.length_map]; exact hlt
          have hlt2 : k < ((b₁.sites e.length).map fun (s : Site) => { s with time := .seq (.const 0) :: s.time }).length := by
            rw [List.length_map, ← hlen]; exact hlt
          have hg1 : ((Code.seq a₁ a₂).sites e.length).getD k default
              = { (a₁.sites e.length).getD k default with
                  time := .seq (.const 0) :: ((a₁.sites e.length).getD k default).time } := by
            simp only [Code.sites, List.getD_eq_getElem?_getD,
              List.getElem?_append_left hlt1, List.getElem?_map,
              List.getElem?_eq_getElem hlt, Option.map_some, Option.getD_some]
          have hg2 : ((Code.seq b₁ b₂).sites e.length).getD k default
              = { (b₁.sites e.length).getD k default with
                  time := .seq (.const 0) :: ((b₁.sites e.length).getD k default).time } := by
            simp only [Code.sites, List.getD_eq_getElem?_getD,
              List.getElem?_append_left hlt2, List.getElem?_map,
              List.getElem?_eq_getElem (hlen ▸ hlt), Option.map_some, Option.getD_some]
          rw [hg1] at hv hcond
          refine .inl ⟨_, (ih₁ hc.1 hs.1).mpr ⟨k, hlt, v, hv, hcond, rfl⟩, ?_⟩
          rw [hg1, hg2]; rfl
        · have hge : (a₁.sites e.length).length ≤ k := Nat.le_of_not_lt hlt
          let k' := k - (a₁.sites e.length).length
          have hk' : k' < (a₂.sites e.length).length := by omega
          have hk2' : k' < (b₂.sites e.length).length := (sameControl_sites hc.2 e.length).1 ▸ hk'
          have hge1 : ((a₁.sites e.length).map fun (s : Site) => { s with time := .seq (.const 0) :: s.time }).length ≤ k := by
            rw [List.length_map]; exact hge
          have hge2 : ((b₁.sites e.length).map fun (s : Site) => { s with time := .seq (.const 0) :: s.time }).length ≤ k := by
            rw [List.length_map, ← hlen]; exact hge
          have hg1 : ((Code.seq a₁ a₂).sites e.length).getD k default
              = { (a₂.sites e.length).getD k' default with
                  time := .seq (.const 1) :: ((a₂.sites e.length).getD k' default).time } := by
            simp only [Code.sites, List.getD_eq_getElem?_getD]
            rw [List.getElem?_append_right hge1]
            simp only [List.length_map, List.getElem?_map]
            have hsub : k - (a₁.sites e.length).length = k' := rfl
            rw [hsub, List.getElem?_eq_getElem hk']
            rfl
          have hg2 : ((Code.seq b₁ b₂).sites e.length).getD k default
              = { (b₂.sites e.length).getD k' default with
                  time := .seq (.const 1) :: ((b₂.sites e.length).getD k' default).time } := by
            simp only [Code.sites, List.getD_eq_getElem?_getD]
            rw [List.getElem?_append_right hge2]
            simp only [List.length_map, ← hlen, List.getElem?_map]
            have hsub : k - (a₁.sites e.length).length = k' := rfl
            rw [hsub, List.getElem?_eq_getElem hk2']
            rfl
          rw [hg1] at hv hcond
          refine .inr ⟨_, (ih₂ hc.2 hs.2).mpr ⟨k', hk', v, hv, hcond, rfl⟩, ?_⟩
          rw [hg1, hg2]; rfl
    | _ => simp [Code.sameControl] at hc
  | loop par lo hi body ih =>
    cases b with
    | loop par' lo' hi' body' =>
      simp only [Code.sameControl, Bool.and_eq_true, beq_iff_eq] at hc
      obtain ⟨⟨⟨rfl, rfl⟩, rfl⟩, hb⟩ := hc
      simp only [Code.scoped, Bool.and_eq_true] at hs
      obtain ⟨⟨hlo, hhi⟩, hbody⟩ := hs
      have ih' : ∀ i : Int, ∀ {p}, _ := fun i p => ih hb (e := e ++ [i]) (p := p) (by simpa using hbody)
      simp only [List.length_append, List.length_cons, List.length_nil, Nat.zero_add] at ih'
      have hvar : ∀ (i : Int) (v : Env), (Ix.var e.length).eval (e ++ i :: v) = i := by
        intro i v; simp [Ix.eval, List.getD_eq_getElem?_getD]
      have assoc : ∀ (i : Int) (v : Env), e ++ [i] ++ v = e ++ i :: v := by simp
      have hlen := (sameControl_sites hb (e.length + 1)).1
      simp only [pairTrace, List.mem_flatMap, List.mem_map, mem_span]
      constructor
      · rintro ⟨i, hspan, q, hq, rfl⟩
        obtain ⟨k, hk, v, hv, hcond, rfl⟩ := (ih' i).mp hq
        refine ⟨k, by simp [Code.sites, hk], i :: v, ?_⟩
        have hg1 : ((Code.loop par lo hi body).sites e.length).getD k default =
            ⟨((body.sites (e.length + 1)).getD k default).depth + 1,
              .le lo (.var e.length) :: .le (.add (.var e.length) (.const 1)) hi ::
                ((body.sites (e.length + 1)).getD k default).conds,
              (if par then .par (.var e.length) else .seq (.var e.length)) ::
                ((body.sites (e.length + 1)).getD k default).time,
              ((body.sites (e.length + 1)).getD k default).stmt⟩ := by
          simp only [Code.sites, List.getD_eq_getElem?_getD, List.getElem?_map,
            List.getElem?_eq_getElem hk, Option.map_some, Option.getD_some]
        have hg2 : ((Code.loop par lo hi body').sites e.length).getD k default =
            ⟨((body'.sites (e.length + 1)).getD k default).depth + 1,
              .le lo (.var e.length) :: .le (.add (.var e.length) (.const 1)) hi ::
                ((body'.sites (e.length + 1)).getD k default).conds,
              (if par then .par (.var e.length) else .seq (.var e.length)) ::
                ((body'.sites (e.length + 1)).getD k default).time,
              ((body'.sites (e.length + 1)).getD k default).stmt⟩ := by
          simp only [Code.sites, List.getD_eq_getElem?_getD, List.getElem?_map,
            List.getElem?_eq_getElem (hlen ▸ hk), Option.map_some, Option.getD_some]
        rw [hg1, hg2]
        refine ⟨by simp [hv], ?_, ?_⟩
        · intro c hc'
          simp only [List.mem_cons] at hc'
          rcases hc' with rfl | rfl | hc'
          · simp only [Cond.eval, hvar, Ix.eval_scoped hlo, decide_eq_true_eq]; exact hspan.1
          · simp only [Cond.eval, Ix.eval, Ix.eval_scoped hhi, decide_eq_true_eq]
            have := hvar i v
            simp only [Ix.eval] at this
            rw [this]; omega
          · rw [← assoc]; exact hcond c hc'
        · cases par <;> simp [Site.time_at, Mark.eval, hvar, assoc]
      · rintro ⟨k, hk, v, hv, hcond, rfl⟩
        simp only [Code.sites, List.length_map] at hk
        have hg1 : ((Code.loop par lo hi body).sites e.length).getD k default =
            ⟨((body.sites (e.length + 1)).getD k default).depth + 1,
              .le lo (.var e.length) :: .le (.add (.var e.length) (.const 1)) hi ::
                ((body.sites (e.length + 1)).getD k default).conds,
              (if par then .par (.var e.length) else .seq (.var e.length)) ::
                ((body.sites (e.length + 1)).getD k default).time,
              ((body.sites (e.length + 1)).getD k default).stmt⟩ := by
          simp only [Code.sites, List.getD_eq_getElem?_getD, List.getElem?_map,
            List.getElem?_eq_getElem hk, Option.map_some, Option.getD_some]
        have hg2 : ((Code.loop par lo hi body').sites e.length).getD k default =
            ⟨((body'.sites (e.length + 1)).getD k default).depth + 1,
              .le lo (.var e.length) :: .le (.add (.var e.length) (.const 1)) hi ::
                ((body'.sites (e.length + 1)).getD k default).conds,
              (if par then .par (.var e.length) else .seq (.var e.length)) ::
                ((body'.sites (e.length + 1)).getD k default).time,
              ((body'.sites (e.length + 1)).getD k default).stmt⟩ := by
          simp only [Code.sites, List.getD_eq_getElem?_getD, List.getElem?_map,
            List.getElem?_eq_getElem (hlen ▸ hk), Option.map_some, Option.getD_some]
        rw [hg1] at hv hcond
        cases v with
        | nil => simp at hv
        | cons i v =>
          have h1 := hcond _ List.mem_cons_self
          have h2 := hcond _ (List.mem_cons_of_mem _ List.mem_cons_self)
          simp only [Cond.eval, hvar, Ix.eval_scoped hlo, decide_eq_true_eq] at h1
          simp only [Cond.eval, Ix.eval, Ix.eval_scoped hhi, decide_eq_true_eq] at h2
          have h3 := hvar i v
          simp only [Ix.eval] at h3
          rw [h3] at h2
          refine ⟨i, ⟨h1, by omega⟩, _, (ih' i).mpr ⟨k, hk, v, by simpa using hv, fun c hc' => ?_, rfl⟩, ?_⟩
          · rw [assoc]; exact hcond c (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ hc'))
          · rw [hg1, hg2]
            cases par <;> simp [Site.time_at, Mark.eval, hvar, assoc]
    | _ => simp [Code.sameControl] at hc
  | guard c body ih =>
    cases b with
    | guard c' body' =>
      simp only [Code.sameControl, Bool.and_eq_true, beq_iff_eq] at hc
      obtain ⟨rfl, hb⟩ := hc
      simp only [Code.scoped, Bool.and_eq_true] at hs
      have hlen := (sameControl_sites hb e.length).1
      simp only [pairTrace]
      constructor
      · intro hp
        split at hp
        · rename_i hcg
          obtain ⟨k, hk, v, hv, hcond, rfl⟩ := (ih hb hs.2).mp hp
          refine ⟨k, by simp [Code.sites, hk], v, ?_⟩
          have hg1 : ((Code.guard c body).sites e.length).getD k default =
              { (body.sites e.length).getD k default with
                conds := c :: ((body.sites e.length).getD k default).conds } := by
            simp only [Code.sites, List.getD_eq_getElem?_getD, List.getElem?_map,
              List.getElem?_eq_getElem hk, Option.map_some, Option.getD_some]
          have hg2 : ((Code.guard c body').sites e.length).getD k default =
              { (body'.sites e.length).getD k default with
                conds := c :: ((body'.sites e.length).getD k default).conds } := by
            simp only [Code.sites, List.getD_eq_getElem?_getD, List.getElem?_map,
              List.getElem?_eq_getElem (hlen ▸ hk), Option.map_some, Option.getD_some]
          rw [hg1, hg2]
          refine ⟨hv, fun c' hc' => ?_, rfl⟩
          rcases List.mem_cons.mp hc' with rfl | hc'
          · rw [Cond.eval_scoped hs.1]; exact hcg
          · exact hcond c' hc'
        · simp at hp
      · rintro ⟨k, hk, v, hv, hcond, rfl⟩
        simp only [Code.sites, List.length_map] at hk
        have hg1 : ((Code.guard c body).sites e.length).getD k default =
            { (body.sites e.length).getD k default with
              conds := c :: ((body.sites e.length).getD k default).conds } := by
          simp only [Code.sites, List.getD_eq_getElem?_getD, List.getElem?_map,
            List.getElem?_eq_getElem hk, Option.map_some, Option.getD_some]
        have hg2 : ((Code.guard c body').sites e.length).getD k default =
            { (body'.sites e.length).getD k default with
              conds := c :: ((body'.sites e.length).getD k default).conds } := by
          simp only [Code.sites, List.getD_eq_getElem?_getD, List.getElem?_map,
            List.getElem?_eq_getElem (hlen ▸ hk), Option.map_some, Option.getD_some]
        rw [hg1] at hv hcond
        have hcg := hcond c List.mem_cons_self
        rw [Cond.eval_scoped hs.1] at hcg
        simp only [hcg, ite_true]
        rw [hg1, hg2]
        exact (ih hb hs.2).mpr ⟨k, hk, v, hv, fun c' hc' => hcond c' (List.mem_cons_of_mem _ hc'), rfl⟩
    | _ => simp [Code.sameControl] at hc
  | assign s =>
    cases b with
    | assign t =>
      simp only [pairTrace, Code.sites, List.mem_singleton, List.length_singleton]
      constructor
      · rintro rfl
        exact ⟨0, Nat.zero_lt_one, [], rfl, by simp, by simp [Site.time_at]⟩
      · rintro ⟨k, hk, v, hv, _, rfl⟩
        have hk0 : k = 0 := by omega
        subst hk0
        simp only [List.getD_eq_getElem?_getD, List.getElem?_cons_zero, Option.getD_some,
          List.length_eq_zero_iff] at hv ⊢
        simp [hv, Site.time_at]
    | _ => simp [Code.sameControl] at hc

/-! ## Execution of paired traces -/

section
variable {V : Type} (I : Interp V)

private theorem runAll_cons (p : Time × Event) (l : List (Time × Event)) (m : Mem V) :
    runAll I (p :: l) m = runAll I l (p.2.run I m) := rfl

private theorem runAll_none_written (l : List (Time × Event)) (m : Mem V) (c : Cell)
    (h : ∀ p ∈ l, p.2.write ≠ c) : runAll I l m c = m c := by
  induction l generalizing m with
  | nil => rfl
  | cons p l ih =>
    rw [runAll_cons]
    have hp : c ≠ p.2.write := fun heq => h p List.mem_cons_self heq.symm
    rw [ih _ (fun q hq => h q (List.mem_cons_of_mem _ hq))]
    simp [Event.run, hp]

private theorem runAll_last_written (pre post : List (Time × Event)) (w : Time × Event)
    (m : Mem V) (c : Cell) (hw : w.2.write = c)
    (hpost : ∀ u ∈ post, u.2.write ≠ c) :
    runAll I (pre ++ w :: post) m c =
      I.store c.array (w.2.value.eval I (runAll I pre m)) := by
  rw [runAll_append, runAll_cons]
  rw [runAll_none_written I post _ c hpost]
  simp [Event.run, hw]

/-- If every event in a paired trace computes the same value in both programs and every
    read sees an equal cell value, then all non-scratch cells end equal. -/
private theorem runPairs_same (scratch : List String)
    (l : List (Time × Event × Event))
    (sorted : l.Pairwise fun p q => earlier p.1 q.1 = true)
    (shape : ∀ p ∈ l, ∀ m₁ m₂ : Mem V,
      (∀ n < p.2.1.value.reads.length,
        m₁ (p.2.1.value.reads.getD n default) = m₂ (p.2.2.value.reads.getD n default)) →
      p.2.1.value.eval I m₁ = p.2.2.value.eval I m₂)
    (storeEq : ∀ p ∈ l, ∀ v, I.store p.2.1.write.array v = I.store p.2.2.write.array v)
    (readOk : ∀ p ∈ l, ∀ n < p.2.1.value.reads.length,
      let c₁ := p.2.1.value.reads.getD n default
      let c₂ := p.2.2.value.reads.getD n default
      -- Case 1: untouched array (writes match pointwise)
      (c₁ = c₂ ∧ ∀ q ∈ l, (q.2.1.write = c₁ ↔ q.2.2.write = c₂)) ∨
      -- Case 2: initial memory (no prior write in either program)
      (c₁ = c₂ ∧ (∀ q ∈ l, earlier q.1 p.1 = true → q.2.1.write ≠ c₁) ∧
        (∀ q ∈ l, earlier q.1 p.1 = true → q.2.2.write ≠ c₂)) ∨
      -- Case 3: witness earlier write with no clobber in either program
      (∃ w ∈ l, earlier w.1 p.1 = true ∧ w.2.1.write = c₁ ∧ w.2.2.write = c₂ ∧
        (∀ u ∈ l, earlier w.1 u.1 = true → earlier u.1 p.1 = true → u.2.1.write ≠ c₁) ∧
        (∀ u ∈ l, earlier w.1 u.1 = true → earlier u.1 p.1 = true → u.2.2.write ≠ c₂)))
    (finalOk : ∀ c : Cell, c.array ∉ scratch →
      (∀ q ∈ l, q.2.2.write = c → q.2.1.write = c) ∧
      (∀ q ∈ l, q.2.1.write = c →
        q.2.2.write = c ∨ ∃ w ∈ l, earlier q.1 w.1 = true ∧ w.2.1.write = c ∧ w.2.2.write = c))
    (m : Mem V) :
    Mem.Same scratch
      (runAll I (l.map fun p => (p.1, p.2.2)) m)
      (runAll I (l.map fun p => (p.1, p.2.1)) m) := by
  let l₁ := l.map fun p => (p.1, p.2.1)
  let l₂ := l.map fun p => (p.1, p.2.2)
  have order_idx : ∀ {i j : Nat} (hi : i < l.length) (hj : j < l.length),
      i < j → earlier l[i].1 l[j].1 = true := fun {i j} hi hj hij =>
    (List.pairwise_iff_getElem.mp sorted) i j hi hj hij
  have idx_lt_of_earlier : ∀ {i j : Nat} (hi : i < l.length) (hj : j < l.length),
      earlier l[i].1 l[j].1 = true → i < j := by
    intro i j hi hj he
    rcases Nat.lt_trichotomy i j with hlt | rfl | hgt
    · exact hlt
    · exact (earlier_asymm he he).elim
    · exact (earlier_asymm he (order_idx hj hi hgt)).elim
  -- Every step i computes the exact same value in both programs.
  have stepEq : ∀ i (hi : i < l.length),
      l[i].2.1.value.eval I (runAll I (l₁.take i) m) =
      l[i].2.2.value.eval I (runAll I (l₂.take i) m) := by
    intro i
    induction i using Nat.strongRecOn with
    | ind i ih =>
      intro hi
      have hmem : l[i] ∈ l := List.getElem_mem hi
      apply shape l[i] hmem
      intro n hn
      rcases readOk l[i] hmem n hn with ⟨hc, hunt⟩ | ⟨hc, hno1, hno2⟩ | ⟨w, hw, hlt, hw1, hw2, hnc1, hnc2⟩
      · -- Case 1: untouched array
        rw [← hc] at hunt ⊢
        clear hc
        have runAll_single : ∀ (p : Time × Event) (m' : Mem V),
            runAll I [p] m' = p.2.run I m' := fun _ _ => rfl
        suffices ∀ k (hk : k ≤ i),
            runAll I (l₁.take k) m (l[i].2.1.value.reads.getD n default) =
            runAll I (l₂.take k) m (l[i].2.1.value.reads.getD n default) from this i (Nat.le_refl _)
        intro k hk
        induction k with
        | zero => rfl
        | succ k ihk =>
          have hkl : k < l.length := by omega
          have h1 : l₁.take (k + 1) = l₁.take k ++ [(l[k].1, l[k].2.1)] := by
            simp [l₁, List.take_succ_eq_append_getElem, hkl]
          have h2 : l₂.take (k + 1) = l₂.take k ++ [(l[k].1, l[k].2.2)] := by
            simp [l₂, List.take_succ_eq_append_getElem, hkl]
          rw [h1, h2, runAll_append, runAll_append, runAll_single, runAll_single]
          simp only [Event.run]
          have hiff := hunt l[k] (List.getElem_mem hkl)
          by_cases heq : l[i].2.1.value.reads.getD n default = l[k].2.1.write
          · have heq' : l[i].2.1.value.reads.getD n default = l[k].2.2.write :=
              (hiff.mp heq.symm).symm
            simp only [heq, ite_true]
            have h2eq : l[k].2.1.write = l[k].2.2.write := heq.symm.trans heq'
            simp only [h2eq, ite_true]
            rw [ih k (by omega) hkl]
          · have hne' : l[i].2.1.value.reads.getD n default ≠ l[k].2.2.write := fun h =>
              heq (hiff.mpr h.symm).symm
            simp only [heq, hne', ite_false]
            exact ihk (by omega)
      · -- Case 2: initial memory
        rw [← hc]
        rw [runAll_none_written I (l₁.take i) m _ (by
          intro q hq
          obtain ⟨j, hj, rfl⟩ := List.mem_iff_getElem.mp hq
          simp only [List.length_take, l₁, List.length_map] at hj
          have hjl : j < l.length := by omega
          have hji : j < i := by omega
          simp only [List.getElem_take, l₁, List.getElem_map]
          exact hno1 l[j] (List.getElem_mem hjl) (order_idx hjl hi hji))]
        rw [runAll_none_written I (l₂.take i) m _ (by
          intro q hq
          obtain ⟨j, hj, rfl⟩ := List.mem_iff_getElem.mp hq
          simp only [List.length_take, l₂, List.length_map] at hj
          have hjl : j < l.length := by omega
          have hji : j < i := by omega
          simp only [List.getElem_take, l₂, List.getElem_map]
          exact hc ▸ hno2 l[j] (List.getElem_mem hjl) (order_idx hjl hi hji))]
      · -- Case 3: witness earlier write
        obtain ⟨j, hj, rfl⟩ := List.mem_iff_getElem.mp hw
        have hji : j < i := idx_lt_of_earlier hj hi hlt
        have hsplit1 : l₁.take i = l₁.take j ++ (l[j].1, l[j].2.1) :: (l₁.take i).drop (j + 1) := by
          have hj1 : j < (l₁.take i).length := by simp [l₁]; omega
          have hget : (l₁.take i)[j] = (l[j].1, l[j].2.1) := by simp [l₁]
          have htk : (l₁.take i).take j = l₁.take j := by
            rw [List.take_take, Nat.min_eq_left (Nat.le_of_lt hji)]
          calc l₁.take i
              = (l₁.take i).take j ++ (l₁.take i).drop j := (List.take_append_drop j _).symm
            _ = l₁.take j ++ (l[j].1, l[j].2.1) :: (l₁.take i).drop (j + 1) := by
                rw [htk, List.drop_eq_getElem_cons hj1, hget]
        have hsplit2 : l₂.take i = l₂.take j ++ (l[j].1, l[j].2.2) :: (l₂.take i).drop (j + 1) := by
          have hj2 : j < (l₂.take i).length := by simp [l₂]; omega
          have hget : (l₂.take i)[j] = (l[j].1, l[j].2.2) := by simp [l₂]
          have htk : (l₂.take i).take j = l₂.take j := by
            rw [List.take_take, Nat.min_eq_left (Nat.le_of_lt hji)]
          calc l₂.take i
              = (l₂.take i).take j ++ (l₂.take i).drop j := (List.take_append_drop j _).symm
            _ = l₂.take j ++ (l[j].1, l[j].2.2) :: (l₂.take i).drop (j + 1) := by
                rw [htk, List.drop_eq_getElem_cons hj2, hget]
        rw [hsplit1, hsplit2]
        rw [runAll_last_written I _ _ _ m _ hw1 (by
          intro u hu
          obtain ⟨t, ht, rfl⟩ := List.mem_iff_getElem.mp hu
          simp only [List.length_drop, List.length_take, l₁, List.length_map] at ht
          have htl : j + 1 + t < l.length := by omega
          have hti : j + 1 + t < i := by omega
          simp only [List.getElem_drop, List.getElem_take, l₁, List.getElem_map]
          exact hnc1 l[j + 1 + t] (List.getElem_mem htl)
            (order_idx hj htl (by omega)) (order_idx htl hi hti))]
        rw [runAll_last_written I _ _ _ m _ hw2 (by
          intro u hu
          obtain ⟨t, ht, rfl⟩ := List.mem_iff_getElem.mp hu
          simp only [List.length_drop, List.length_take, l₂, List.length_map] at ht
          have htl : j + 1 + t < l.length := by omega
          have hti : j + 1 + t < i := by omega
          simp only [List.getElem_drop, List.getElem_take, l₂, List.getElem_map]
          exact hnc2 l[j + 1 + t] (List.getElem_mem htl)
            (order_idx hj htl (by omega)) (order_idx htl hi hti))]
        rw [ih j hji hj]
        have hst := storeEq l[j] (List.getElem_mem hj)
          (l[j].2.2.value.eval I (runAll I (l₂.take j) m))
        rw [hw1, hw2] at hst
        exact hst
  -- Final memory agrees on every non-scratch cell.
  intro c hc
  obtain ⟨hf21, hf12⟩ := finalOk c hc
  by_cases hwr : ∃ j, ∃ hj : j < l.length, l[j].2.1.write = c
  · -- Pick the LAST write to c in l₁.
    have hex : ∃ j, j < l.length ∧
        (∃ hj : j < l.length, l[j].2.1.write = c) ∧
        ∀ t (ht : t < l.length), j < t → l[t].2.1.write ≠ c := by
      obtain ⟨j₀, hj₀, hw₀⟩ := hwr
      suffices ∀ d, ∀ j (hj : j < l.length), l.length - j ≤ d → l[j].2.1.write = c →
          ∃ k, k < l.length ∧ (∃ hk : k < l.length, l[k].2.1.write = c) ∧
            ∀ t (ht : t < l.length), k < t → l[t].2.1.write ≠ c from
        this l.length j₀ hj₀ (by omega) hw₀
      intro d
      induction d with
      | zero => intro j hj hd; omega
      | succ d ihd =>
        intro j hj hd hwj
        by_cases hlat : ∃ t, ∃ ht : t < l.length, j < t ∧ l[t].2.1.write = c
        · obtain ⟨t, ht, hjt, hwt⟩ := hlat
          exact ihd t ht (by omega) hwt
        · refine ⟨j, hj, ⟨hj, hwj⟩, fun t ht hjt hwt => hlat ⟨t, ht, hjt, hwt⟩⟩
    obtain ⟨j, hj, ⟨_, hw1⟩, hlast1⟩ := hex
    have hw2 : l[j].2.2.write = c := by
      rcases hf12 l[j] (List.getElem_mem hj) hw1 with h | ⟨w, hw, hlt, hwc, _⟩
      · exact h
      · obtain ⟨t, ht, rfl⟩ := List.mem_iff_getElem.mp hw
        exact (hlast1 t ht (idx_lt_of_earlier hj ht hlt) hwc).elim
    have hlast2 : ∀ t (ht : t < l.length), j < t → l[t].2.2.write ≠ c := fun t ht hjt hwt =>
      hlast1 t ht hjt (hf21 l[t] (List.getElem_mem ht) hwt)
    have hsplit1 : l₁ = l₁.take j ++ (l[j].1, l[j].2.1) :: l₁.drop (j + 1) := by
      have hj1 : j < l₁.length := by simp [l₁, hj]
      calc l₁ = l₁.take j ++ l₁.drop j := (List.take_append_drop j l₁).symm
        _ = l₁.take j ++ (l[j].1, l[j].2.1) :: l₁.drop (j + 1) := by
            rw [List.drop_eq_getElem_cons hj1]; simp [l₁]
    have hsplit2 : l₂ = l₂.take j ++ (l[j].1, l[j].2.2) :: l₂.drop (j + 1) := by
      have hj2 : j < l₂.length := by simp [l₂, hj]
      calc l₂ = l₂.take j ++ l₂.drop j := (List.take_append_drop j l₂).symm
        _ = l₂.take j ++ (l[j].1, l[j].2.2) :: l₂.drop (j + 1) := by
            rw [List.drop_eq_getElem_cons hj2]; simp [l₂]
    show runAll I l₂ m c = runAll I l₁ m c
    rw [hsplit1, hsplit2]
    rw [runAll_last_written I _ _ _ m c hw2 (by
      intro u hu
      obtain ⟨t, ht, rfl⟩ := List.mem_iff_getElem.mp hu
      simp only [List.length_drop, l₂, List.length_map] at ht
      have htl : j + 1 + t < l.length := by omega
      simp only [List.getElem_drop, l₂, List.getElem_map]
      exact hlast2 (j + 1 + t) htl (by omega))]
    rw [runAll_last_written I _ _ _ m c hw1 (by
      intro u hu
      obtain ⟨t, ht, rfl⟩ := List.mem_iff_getElem.mp hu
      simp only [List.length_drop, l₁, List.length_map] at ht
      have htl : j + 1 + t < l.length := by omega
      simp only [List.getElem_drop, l₁, List.getElem_map]
      exact hlast1 (j + 1 + t) htl (by omega))]
    rw [stepEq j hj]
  · -- Neither program writes c.
    have hno1 : ∀ p ∈ l₁, p.2.write ≠ c := by
      intro p hp
      obtain ⟨j, hj, rfl⟩ := List.mem_iff_getElem.mp hp
      simp only [l₁, List.length_map] at hj
      simp only [l₁, List.getElem_map]
      exact fun hw => hwr ⟨j, hj, hw⟩
    have hno2 : ∀ p ∈ l₂, p.2.write ≠ c := by
      intro p hp
      obtain ⟨j, hj, rfl⟩ := List.mem_iff_getElem.mp hp
      simp only [l₂, List.length_map] at hj
      simp only [l₂, List.getElem_map]
      exact fun hw => hwr ⟨j, hj, hf21 l[j] (List.getElem_mem hj) hw⟩
    show runAll I l₂ m c = runAll I l₁ m c
    rw [runAll_none_written I l₁ m c hno1, runAll_none_written I l₂ m c hno2]

end

/-! ## The storage-remapping certificate -/

/-- Witness earlier writes (or initial memory) for read `read` of statement `site`. -/
structure RemapRead where
  site : Nat
  read : Nat
  images : List Image
  initialWhen : Cond := .no
  deriving Repr

/-- Witness later unmoved writes overwriting a write moved out of a non-scratch array. -/
structure Overwrite where
  site : Nat
  images : List Image
  deriving Repr

/-- Certificate that `target` remaps storage from `source` (contraction or renaming)
    while leaving every cell outside `scratch` unchanged, for all sizes satisfying `given`. -/
structure RemapCert where
  sizes : Nat
  given : Cond
  /-- Arrays whose final values may differ (contracted or renamed scratch arrays). -/
  scratch : List String
  /-- Pairs `(oldArray, newArray)` whose element storage representation must agree. -/
  alike : List (String × String) := []
  /-- Arrays whose accesses changed between `source` and `target`. -/
  affected : List String
  /-- Value-flow witnesses for reads touching any array in `affected`. -/
  reads : List RemapRead
  /-- Final-overwrite witnesses for writes moved out of a non-scratch array. -/
  overwrites : List Overwrite := []
  deriving Repr

namespace RemapCert

open Certificate

variable (c : RemapCert)

/-- What the arithmetic has to allow: renamed array pairs keep the same value on store. -/
def Alike {V : Type} (I : Interp V) : Prop :=
  ∀ p ∈ c.alike, ∀ v, I.store p.1 v = I.store p.2 v

def writeAlike (a b : String) : Bool :=
  a == b || c.alike.contains (a, b)

def readImages (k n : Nat) : List Image :=
  (c.reads.filter fun x => x.site = k ∧ x.read = n).flatMap (·.images)

def readInitial (k n : Nat) : Cond :=
  any ((c.reads.filter fun x => x.site = k ∧ x.read = n).map (·.initialWhen))

def overwriteImages (k : Nat) : List Image :=
  (c.overwrites.filter fun x => x.site = k).flatMap (·.images)

def told (n : Nat) (what : String) : String := what ++ " " ++ toString n

/-- Structural checks decided without arithmetic. -/
def shapes (source target : Code) (old new : List Site) : List Obligation :=
  plain "a bound, a guard or an assumption uses a loop that is not around it"
    (source.scoped c.sizes && target.scoped c.sizes && c.given.scoped c.sizes) ++
  plain "source and target do not have the same control flow and operations"
    (source.sameControl target) ++
  (List.range old.length).flatMap fun k =>
    let s := old.getD k default
    let t := new.getD k default
    plain (told k "storage representation differs at statement")
      (c.writeAlike s.stmt.write.array t.stmt.write.array) ++
    (if s.stmt.write = t.stmt.write then [] else
      plain (told k "a changed write is not in affected arrays at statement")
        (c.affected.contains s.stmt.write.array && c.affected.contains t.stmt.write.array) ++
      plain (told k "target writes a changed cell into a non-scratch array at statement")
        (c.scratch.contains t.stmt.write.array))

def readExistsObl (old new : List Site) (k n : Nat) : Obligation :=
  let s := old.getD k default
  let t := new.getD k default
  let a₁ := s.stmt.value.reads.getD n default
  let a₂ := t.stmt.value.reads.getD n default
  let p := first (c.sizes + s.depth)
  let initW := c.readInitial k n
  let imgs := c.readImages k n
  let initCond : Cond :=
    if a₁.array = a₂.array ∧ a₁.index.length = a₂.index.length then
      all (initW.at p :: equal (a₁.index.map (·.at p)) (a₂.index.map (·.at p)))
    else .no
  let imgConds : List Cond := imgs.map fun x =>
    let w₁ := old.getD x.site default
    let w₂ := new.getD x.site default
    let q : Place := fun m => bif Nat.blt m c.sizes then .var m
      else (x.loops.getD (m - c.sizes) (.const 0)).at p
    if x.site < old.length ∧ x.loops.length = w₁.depth ∧
        w₁.stmt.write.array = a₁.array ∧ w₁.stmt.write.index.length = a₁.index.length ∧
        w₂.stmt.write.array = a₂.array ∧ w₂.stmt.write.index.length = a₂.index.length then
      all (x.when.at p :: w₁.conds.map (·.at q) ++
        equal (w₁.stmt.write.index.map (·.at q)) (a₁.index.map (·.at p)) ++
        equal (w₂.stmt.write.index.map (·.at q)) (a₂.index.map (·.at p)) ++
        [any ((cases (w₁.time.map (·.at q)) (s.time.map (·.at p))).map all)])
    else .no
  ⟨c.sizes + s.depth, c.given :: s.conds.map (·.at p),
    [⟨told k s!"read {n} of {a₁.array} -> {a₂.array} has a matching source at statement",
      [], any (initCond :: imgConds)⟩]⟩

def readInitNoWrite (old new : List Site) (k n : Nat) : List Obligation :=
  let s := old.getD k default
  let t := new.getD k default
  let a₁ := s.stmt.value.reads.getD n default
  let a₂ := t.stmt.value.reads.getD n default
  let p := first (c.sizes + s.depth)
  let initW := c.readInitial k n
  if initW == .no then [] else
    (List.range old.length).flatMap fun j =>
      let u₁ := old.getD j default
      let u₂ := new.getD j default
      let q := second c.sizes s.depth
      (if u₁.stmt.write.array = a₁.array ∧ u₁.stmt.write.index.length = a₁.index.length then
        [⟨c.sizes + s.depth + u₁.depth,
          c.given :: initW.at p :: s.conds.map (·.at p) ++ u₁.conds.map (·.at q),
          (cases (u₁.time.map (·.at q)) (s.time.map (·.at p))).map fun was =>
            ⟨told k (told j s!"initial read of {a₁.array} overwritten in source between statements"),
              equal (u₁.stmt.write.index.map (·.at q)) (a₁.index.map (·.at p)) ++ was, .no⟩⟩]
      else []) ++
      (if u₂.stmt.write.array = a₂.array ∧ u₂.stmt.write.index.length = a₂.index.length then
        [⟨c.sizes + s.depth + u₁.depth,
          c.given :: initW.at p :: s.conds.map (·.at p) ++ u₁.conds.map (·.at q),
          (cases (u₁.time.map (·.at q)) (s.time.map (·.at p))).map fun was =>
            ⟨told k (told j s!"initial read of {a₂.array} overwritten in target between statements"),
              equal (u₂.stmt.write.index.map (·.at q)) (a₂.index.map (·.at p)) ++ was, .no⟩⟩]
      else [])

def readNoClobber (old new : List Site) (k n : Nat) : List Obligation :=
  let s := old.getD k default
  let t := new.getD k default
  let a₁ := s.stmt.value.reads.getD n default
  let a₂ := t.stmt.value.reads.getD n default
  let p := first (c.sizes + s.depth)
  (c.readImages k n).flatMap fun x =>
    let w₁ := old.getD x.site default
    let w₂ := new.getD x.site default
    let qw : Place := fun m => bif Nat.blt m c.sizes then .var m
      else (x.loops.getD (m - c.sizes) (.const 0)).at p
    if x.site < old.length ∧ x.loops.length = w₁.depth ∧
        w₁.stmt.write.array = a₁.array ∧ w₁.stmt.write.index.length = a₁.index.length ∧
        w₂.stmt.write.array = a₂.array ∧ w₂.stmt.write.index.length = a₂.index.length then
      (List.range old.length).flatMap fun j =>
        let u₁ := old.getD j default
        let u₂ := new.getD j default
        let qu := second c.sizes s.depth
        let afterW := cases (w₁.time.map (·.at qw)) (u₁.time.map (·.at qu))
        let beforeR := cases (u₁.time.map (·.at qu)) (s.time.map (·.at p))
        let between := afterW.flatMap fun h1 => beforeR.map fun h2 => h1 ++ h2
        (if u₁.stmt.write.array = a₁.array ∧ u₁.stmt.write.index.length = a₁.index.length then
          [⟨c.sizes + s.depth + u₁.depth,
            c.given :: x.when.at p :: s.conds.map (·.at p) ++
              w₁.conds.map (·.at qw) ++ u₁.conds.map (·.at qu),
            between.map fun mid =>
              ⟨told k (told j s!"source cell of {a₁.array} clobbered between statements"),
                equal (u₁.stmt.write.index.map (·.at qu)) (a₁.index.map (·.at p)) ++ mid,
                .no⟩⟩]
        else []) ++
        (if u₂.stmt.write.array = a₂.array ∧ u₂.stmt.write.index.length = a₂.index.length then
          [⟨c.sizes + s.depth + u₁.depth,
            c.given :: x.when.at p :: s.conds.map (·.at p) ++
              w₁.conds.map (·.at qw) ++ u₁.conds.map (·.at qu),
            between.map fun mid =>
              ⟨told k (told j s!"remapped cell of {a₂.array} clobbered between statements"),
                equal (u₂.stmt.write.index.map (·.at qu)) (a₂.index.map (·.at p)) ++ mid,
                .no⟩⟩]
        else [])
    else []

/-- Obligations for read `n` of statement `k`, when it touches an affected array. -/
def readObligations (old new : List Site) (k n : Nat) : List Obligation :=
  let s := old.getD k default
  let t := new.getD k default
  let a₁ := s.stmt.value.reads.getD n default
  let a₂ := t.stmt.value.reads.getD n default
  if a₁ = a₂ && !c.affected.contains a₁.array && !c.affected.contains a₂.array then [] else
    c.readExistsObl old new k n :: c.readInitNoWrite old new k n ++ c.readNoClobber old new k n

/-- Obligations that every write moved out of a non-scratch array is later overwritten. -/
def overwriteObligations (old new : List Site) (k : Nat) : List Obligation :=
  let s := old.getD k default
  let t := new.getD k default
  if c.scratch.contains s.stmt.write.array || s.stmt.write == t.stmt.write then [] else
    let p := first (c.sizes + s.depth)
    [⟨c.sizes + s.depth, c.given :: s.conds.map (·.at p),
      [⟨told k s!"moved write to {s.stmt.write.array} is later overwritten at statement", [],
        any <| (c.overwriteImages k).map fun x =>
          let w₁ := old.getD x.site default
          let w₂ := new.getD x.site default
          let q : Place := fun m => bif Nat.blt m c.sizes then .var m
            else (x.loops.getD (m - c.sizes) (.const 0)).at p
          if x.site < old.length ∧ x.loops.length = w₁.depth ∧
              w₁.stmt.write = w₂.stmt.write ∧
              w₁.stmt.write.array = s.stmt.write.array ∧
              w₁.stmt.write.index.length = s.stmt.write.index.length then
            all (x.when.at p :: w₁.conds.map (·.at q) ++
              equal (w₁.stmt.write.index.map (·.at q)) (s.stmt.write.index.map (·.at p)) ++
              [any ((cases (s.time.map (·.at p)) (w₁.time.map (·.at q))).map all)])
          else .no⟩]⟩]

/-- Everything a storage-remapping certificate leaves to prove. -/
def obligations (source target : Code) : List Obligation :=
  let old := source.sites c.sizes
  let new := target.sites c.sizes
  let each := List.range old.length
  c.shapes source target old new ++
  each.flatMap (fun k =>
    (List.range (old.getD k default).stmt.value.reads.length).flatMap
      (c.readObligations old new k)) ++
  each.flatMap (c.overwriteObligations old new)

/-! ## Soundness -/

private theorem bool_guard_false {p : Prop} [Decidable p] {a b : Bool}
    (h : ¬ (p ∧ a = false ∧ b = false)) : (decide p && !a && !b) = false := by
  cases hb : decide p <;> cases a <;> cases b <;> simp_all

private theorem reads_length_event (s : Stmt) (e : Env) :
    (s.event e).value.reads.length = s.value.reads.length := by
  simp [Stmt.event, Expr.reads_map]

private theorem reads_getD_eval (s : Stmt) (e : Env) {n : Nat}
    (hn : n < s.value.reads.length) :
    (s.event e).value.reads.getD n default = (s.value.reads.getD n default).eval e := by
  simp only [Stmt.event, Expr.reads_map, List.getD_eq_getElem?_getD, List.getElem?_map]
  rw [List.getElem?_eq_getElem hn]
  rfl

theorem same_memory {source target : Code} {e : Env}
    (h : ∀ o ∈ c.obligations source target, o.Holds)
    (he : e.length = c.sizes) (hg : c.given.eval e = true)
    {V : Type} (I : Interp V) (alike : c.Alike I) (m : Mem V) :
    Mem.Same c.scratch (target.exec I e m) (source.exec I e m) := by
  simp only [obligations, shapes, List.mem_append, or_imp, forall_and] at h
  obtain ⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩ := h
  have around := plain_holds h1
  simp only [Bool.and_eq_true] at around
  have hctrl := plain_holds h2
  have hg'' : ∀ w, c.given.Holds (e ++ w) := fun w => by
    rw [Cond.holds_iff, Cond.eval_scoped (by rw [he]; exact around.2)]; exact hg
  generalize hS : source.sites c.sizes = S at *
  generalize hT : target.sites c.sizes = T at *
  have hmeta := sameControl_sites hctrl c.sizes
  rw [hS, hT] at hmeta
  have memP : ∀ {p}, p ∈ pairTrace source target e ↔
      ∃ k < S.length, ∃ v : Env,
        v.length = (S.getD k default).depth ∧
        (∀ x ∈ (S.getD k default).conds, x.eval (e ++ v) = true) ∧
        p = ((S.getD k default).time_at (e ++ v),
          (S.getD k default).stmt.event (e ++ v),
          (T.getD k default).stmt.event (e ++ v)) := fun {p} => by
    have := mem_pairTrace hctrl (e := e) (p := p) (by rw [he]; exact around.1.1)
    rwa [he, hS, hT] at this
  have marks : ∀ (ts : List Mark) (p : Place) (l f : Env), p.Gives l f →
      (ts.map (·.at p)).map (Mark.eval l) = ts.map (Mark.eval f) := by
    intro ts p l f hp
    simp only [List.map_map, List.map_inj_left]
    intro x _
    cases x <;> simp [Mark.at, Mark.eval, Ix.eval_at hp]
  have sooner : ∀ {l f g : Env} {p q : Place} {s t : Site}, p.Gives l f → q.Gives l g →
      (any ((cases (s.time.map (·.at p)) (t.time.map (·.at q))).map all)).Holds l →
      earlier (s.time_at f) (t.time_at g) = true := by
    intro l f g p q s t hp hq h
    rw [any_holds] at h
    obtain ⟨_, hx, h⟩ := h
    obtain ⟨cs, hcs, rfl⟩ := List.mem_map.mp hx
    have := cases_earlier ⟨cs, hcs, all_holds.mp h⟩
    rwa [marks _ _ _ _ hp, marks _ _ _ _ hq] at this
  have hsite : ∀ k < S.length,
      c.writeAlike (S.getD k default).stmt.write.array (T.getD k default).stmt.write.array = true ∧
      ((S.getD k default).stmt.write ≠ (T.getD k default).stmt.write →
        c.affected.contains (S.getD k default).stmt.write.array = true ∧
        c.affected.contains (T.getD k default).stmt.write.array = true ∧
        c.scratch.contains (T.getD k default).stmt.write.array = true) := by
    intro k hk
    have hk' := fun o ho => h3 o (List.mem_flatMap.mpr ⟨k, List.mem_range.mpr hk, ho⟩)
    simp only [List.mem_append, or_imp, forall_and] at hk'
    refine ⟨plain_holds hk'.1, fun hne => ?_⟩
    have h2' := hk'.2
    simp only [hne, ite_false] at h2'
    simp only [List.mem_append, or_imp, forall_and] at h2'
    have haff := plain_holds h2'.1
    simp only [Bool.and_eq_true] at haff
    exact ⟨haff.1, haff.2, plain_holds h2'.2⟩
  rw [Code.exec_eq, Code.exec_eq, ← pairTrace_fst hctrl e, ← pairTrace_snd hctrl e]
  refine runPairs_same I c.scratch (pairTrace source target e) (pairTrace_earlier hctrl e)
    ?_ ?_ ?_ ?_ m
  · -- shape
    intro p hp m₁ m₂ hr
    obtain ⟨k, hk, v, _, _, rfl⟩ := memP.mp hp
    have hsh := (hmeta.2 k hk).2.2.2
    simp only [Stmt.event]
    apply Expr.sameShape_eval I (e ++ v) m₁ m₂ hsh
    intro n hn
    have hn' : n < ((S.getD k default).stmt.event (e ++ v)).value.reads.length := by
      rw [reads_length_event]; exact hn
    have hn2 : n < (T.getD k default).stmt.value.reads.length :=
      (Expr.sameShape_reads_length hsh) ▸ hn
    have h := hr n hn'
    rwa [reads_getD_eval _ _ hn, reads_getD_eval _ _ hn2] at h
  · -- storeEq
    intro p hp val
    obtain ⟨k, hk, v, _, _, rfl⟩ := memP.mp hp
    have hw := (hsite k hk).1
    simp only [writeAlike, Bool.or_eq_true, beq_iff_eq, List.contains_eq_mem,
      decide_eq_true_eq] at hw
    simp only [Stmt.event, Access.eval]
    rcases hw with heq | hmem
    · rw [heq]
    · exact alike _ hmem val
  · -- readOk
    intro p hp n hn
    obtain ⟨k, hk, v, hv, hcond, rfl⟩ := memP.mp hp
    have hsh := (hmeta.2 k hk).2.2.2
    have hn1 : n < (S.getD k default).stmt.value.reads.length := by
      rwa [reads_length_event] at hn
    have hn2 : n < (T.getD k default).stmt.value.reads.length :=
      (Expr.sameShape_reads_length hsh) ▸ hn1
    dsimp only
    rw [reads_getD_eval _ _ hn1, reads_getD_eval _ _ hn2]
    generalize ha1 : (S.getD k default).stmt.value.reads.getD n default = a₁
    generalize ha2 : (T.getD k default).stmt.value.reads.getD n default = a₂
    by_cases hunt : (a₁ = a₂ ∧ c.affected.contains a₁.array = false ∧ c.affected.contains a₂.array = false)
    · -- Case 1: untouched array
      refine .inl ⟨by rw [hunt.1], fun q hq => ?_⟩
      obtain ⟨j, hj, u, _, _, rfl⟩ := memP.mp hq
      have hst := (hsite j hj).2
      by_cases hweq : (S.getD j default).stmt.write = (T.getD j default).stmt.write
      · dsimp only [Stmt.event]; rw [hunt.1, hweq]
      · obtain ⟨ha_s, ha_t, _⟩ := hst hweq
        constructor
        · intro heq
          have harr : (S.getD j default).stmt.write.array = a₁.array := by
            simpa [Stmt.event, Access.eval] using congrArg Cell.array heq
          rw [harr] at ha_s
          rw [hunt.2.1] at ha_s; cases ha_s
        · intro heq
          have harr : (T.getD j default).stmt.write.array = a₂.array := by
            simpa [Stmt.event, Access.eval] using congrArg Cell.array heq
          rw [harr] at ha_t
          rw [hunt.2.2] at ha_t; cases ha_t
    · -- Affected or changed read: use readObligations
      have hguard : (decide (a₁ = a₂) && !c.affected.contains a₁.array && !c.affected.contains a₂.array) = false :=
        bool_guard_false hunt
      have hro := fun o ho => h4 o (List.mem_flatMap.mpr ⟨k, List.mem_range.mpr hk,
        List.mem_flatMap.mpr ⟨n, List.mem_range.mpr hn1, ho⟩⟩)
      simp only [readObligations, ha1, ha2, hguard, Bool.false_eq_true, ite_false,
        List.mem_cons, List.mem_append] at hro
      have hroEx : (c.readExistsObl S T k n).Holds := hro _ (.inl (.inl rfl))
      have hroInit : ∀ o ∈ c.readInitNoWrite S T k n, o.Holds := fun o ho => hro o (.inl (.inr ho))
      have hroClob : ∀ o ∈ c.readNoClobber S T k n, o.Holds := fun o ho => hro o (.inr ho)
      have hp : (first (c.sizes + (S.getD k default).depth)).Gives (e ++ v) (e ++ v) := by
        simpa using first_gives (e := e ++ v) (v := []) (by simp [he, hv])
      have hex := hroEx (e ++ v) (by simp [readExistsObl, he, hv]) (by
        simp only [readExistsObl, List.mem_cons, forall_eq_or_imp]
        exact ⟨hg'' _, (Certificate.conds_at hp).mpr hcond⟩) _ List.mem_cons_self (by simp)
      simp only [ha1, ha2] at hex
      rw [any_holds] at hex
      obtain ⟨_, hmem_cond, hcond_holds⟩ := hex
      rcases List.mem_cons.mp hmem_cond with rfl | hmem_img
      · -- Case 2: initial memory
        split at hcond_holds
        · rename_i harr_len
          simp only [all_holds, List.mem_cons, forall_eq_or_imp] at hcond_holds
          obtain ⟨hinit_holds, heq_idx⟩ := hcond_holds
          have hinit_ne : (c.readInitial k n == .no) = false := by
            cases hbn : (c.readInitial k n == .no) with
            | false => rfl
            | true =>
              have hno : c.readInitial k n = .no := beq_iff_eq.mp hbn
              rw [hno] at hinit_holds
              simp [Cond.at, Cond.no, Cond.Holds, Ix.at, Ix.eval] at hinit_holds
          have hcell_eq : a₁.eval (e ++ v) = a₂.eval (e ++ v) := by
            have := (equal_holds (by simpa using harr_len.2)).mp heq_idx
            rw [at_eval hp, at_eval hp] at this
            simp [Access.eval, harr_len.1, this]
          refine .inr (.inl ⟨hcell_eq, ?_, ?_⟩)
          · intro q hq hlt hwq
            obtain ⟨j, hj, u, hu, hcondu, rfl⟩ := memP.mp hq
            simp only [Stmt.event, Access.eval, Cell.mk.injEq] at hwq
            have hulen : (S.getD j default).stmt.write.index.length = a₁.index.length := by
              simpa using congrArg List.length hwq.2
            have hP : (first (c.sizes + (S.getD k default).depth)).Gives (e ++ (v ++ u)) (e ++ v) := by
              simpa using first_gives (e := e ++ v) (v := u) (by simp [he, hv])
            have hQ := second_gives (w := u) he hv
            have hlt' : earlier ((S.getD j default).time_at (e ++ u))
                ((S.getD k default).time_at (e ++ v)) = true := hlt
            simp only [Site.time_at] at hlt'
            rw [← marks _ _ _ _ hQ, ← marks _ _ _ _ hP] at hlt'
            obtain ⟨was, hwas, hcase⟩ := cases_holds hlt'
            have hinitP : ((c.readInitial k n).at (first (c.sizes + (S.getD k default).depth))).Holds
                (e ++ (v ++ u)) := by
              rw [cond_at hP]
              exact (cond_at hp).mp hinit_holds
            have hobl := hroInit _ (by
              simp only [readInitNoWrite, ha1, ha2, hinit_ne, Bool.false_eq_true, ite_false]
              exact List.mem_flatMap.mpr ⟨j, List.mem_range.mpr hj,
                List.mem_append_left _ (by simp only [hwq.1, hulen, and_self, ite_true]; exact List.mem_cons_self)⟩)
              (e ++ (v ++ u)) (by simp [he, hv, hu, Nat.add_assoc]) (by
                simp only [List.mem_cons, List.mem_append, or_imp, forall_and, forall_eq]
                exact ⟨⟨hg'' _, hinitP, (conds_at hP).mpr hcond⟩, (conds_at hQ).mpr hcondu⟩)
              _ (List.mem_map.mpr ⟨was, hwas, rfl⟩) (by
                simp only [List.mem_append, or_imp, forall_and]
                refine ⟨?_, hcase⟩
                rw [equal_holds (by simpa using hulen), Certificate.at_eval hQ, Certificate.at_eval hP]
                exact hwq.2)
            exact Cond.not_no hobl
          · intro q hq hlt hwq
            obtain ⟨j, hj, u, hu, hcondu, rfl⟩ := memP.mp hq
            simp only [Stmt.event, Access.eval, Cell.mk.injEq] at hwq
            have hulen : (T.getD j default).stmt.write.index.length = a₂.index.length := by
              simpa using congrArg List.length hwq.2
            have hP : (first (c.sizes + (S.getD k default).depth)).Gives (e ++ (v ++ u)) (e ++ v) := by
              simpa using first_gives (e := e ++ v) (v := u) (by simp [he, hv])
            have hQ := second_gives (w := u) he hv
            have hlt' : earlier ((S.getD j default).time_at (e ++ u))
                ((S.getD k default).time_at (e ++ v)) = true := hlt
            simp only [Site.time_at] at hlt'
            rw [← marks _ _ _ _ hQ, ← marks _ _ _ _ hP] at hlt'
            obtain ⟨was, hwas, hcase⟩ := cases_holds hlt'
            have hinitP : ((c.readInitial k n).at (first (c.sizes + (S.getD k default).depth))).Holds
                (e ++ (v ++ u)) := by
              rw [Certificate.cond_at hP]
              exact (Certificate.cond_at hp).mp hinit_holds
            have hobl := hroInit _ (by
              simp only [readInitNoWrite, ha1, ha2, hinit_ne, Bool.false_eq_true, ite_false]
              exact List.mem_flatMap.mpr ⟨j, List.mem_range.mpr hj,
                List.mem_append_right _ (by simp only [hwq.1, hulen, and_self, ite_true]; exact List.mem_cons_self)⟩)
              (e ++ (v ++ u)) (by simp [he, hv, hu, Nat.add_assoc]) (by
                simp only [List.mem_cons, List.mem_append, or_imp, forall_and, forall_eq]
                exact ⟨⟨hg'' _, hinitP, (conds_at hP).mpr hcond⟩, (conds_at hQ).mpr hcondu⟩)
              _ (List.mem_map.mpr ⟨was, hwas, rfl⟩) (by
                simp only [List.mem_append, or_imp, forall_and]
                refine ⟨?_, hcase⟩
                rw [equal_holds (by simpa using hulen), Certificate.at_eval hQ, Certificate.at_eval hP]
                exact hwq.2)
            exact Cond.not_no hobl
        · exact (Cond.not_no hcond_holds).elim
      · -- Case 3: witness earlier write
        obtain ⟨x, hx_mem, rfl⟩ := List.mem_map.mp hmem_img
        split at hcond_holds
        · rename_i hx
          obtain ⟨hx1, hx2, hx3, hx4, hx5, hx6⟩ := hx
          simp only [all_holds, List.mem_cons, List.mem_append, or_imp, forall_and,
            forall_eq, List.not_mem_nil, false_imp_iff, and_true] at hcond_holds
          obtain ⟨⟨⟨⟨hx_when, hx_conds⟩, hx_eq1⟩, hx_eq2⟩, hx_lt⟩ := hcond_holds
          have hq := mapped_gives (ls := x.loops) he hp
          let wv := x.loops.map (·.eval (e ++ v))
          have hwv_len : wv.length = (S.getD x.site default).depth := by simpa [wv] using hx2
          have hw_conds : ∀ y ∈ (S.getD x.site default).conds, y.eval (e ++ wv) = true :=
            (conds_at hq).mp hx_conds
          have hw_mem : ((S.getD x.site default).time_at (e ++ wv),
              (S.getD x.site default).stmt.event (e ++ wv),
              (T.getD x.site default).stmt.event (e ++ wv)) ∈ pairTrace source target e :=
            memP.mpr ⟨x.site, hx1, wv, hwv_len, hw_conds, rfl⟩
          have hw_w1 : ((S.getD x.site default).stmt.event (e ++ wv)).write = a₁.eval (e ++ v) := by
            have := (equal_holds (by simpa using hx4)).mp hx_eq1
            rw [at_eval hq, at_eval hp] at this
            dsimp only [Stmt.event, Access.eval]
            rw [hx3, this]
          have hw_w2 : ((T.getD x.site default).stmt.event (e ++ wv)).write = a₂.eval (e ++ v) := by
            have := (equal_holds (by simpa using hx6)).mp hx_eq2
            rw [at_eval hq, at_eval hp] at this
            dsimp only [Stmt.event, Access.eval]
            rw [hx5, this]
          have hw_lt : earlier ((S.getD x.site default).time_at (e ++ wv))
              ((S.getD k default).time_at (e ++ v)) = true := sooner hq hp hx_lt
          refine .inr (.inr ⟨_, hw_mem, hw_lt, hw_w1, hw_w2, ?_, ?_⟩)
          · -- no clobber in source
            intro u hu hlt1 hlt2 hwu
            obtain ⟨j, hj, uv, huv, hcondu, rfl⟩ := memP.mp hu
            simp only [Stmt.event, Access.eval, Cell.mk.injEq] at hwu
            have hulen : (S.getD j default).stmt.write.index.length = a₁.index.length := by
              simpa using congrArg List.length hwu.2
            have hP : (first (c.sizes + (S.getD k default).depth)).Gives (e ++ (v ++ uv)) (e ++ v) := by
              simpa using first_gives (e := e ++ v) (v := uv) (by simp [he, hv])
            have hQ := second_gives (w := uv) he hv
            have hQW := mapped_gives (ls := x.loops) he hP
            have hlt1' : earlier ((S.getD x.site default).time_at (e ++ wv))
                ((S.getD j default).time_at (e ++ uv)) = true := hlt1
            have hlt2' : earlier ((S.getD j default).time_at (e ++ uv))
                ((S.getD k default).time_at (e ++ v)) = true := hlt2
            simp only [Site.time_at] at hlt1' hlt2'
            rw [← marks _ _ _ _ hQW, ← marks _ _ _ _ hQ] at hlt1'
            rw [← marks _ _ _ _ hQ, ← marks _ _ _ _ hP] at hlt2'
            obtain ⟨was1, hwas1, hcase1⟩ := cases_holds hlt1'
            obtain ⟨was2, hwas2, hcase2⟩ := cases_holds hlt2'
            have hx_whenP : (x.when.at (first (c.sizes + (S.getD k default).depth))).Holds
                (e ++ (v ++ uv)) := by
              rw [cond_at hP]; exact (cond_at hp).mp hx_when
            have hobl := hroClob _ (by
              simp only [readNoClobber, ha1, ha2]
              exact List.mem_flatMap.mpr ⟨x, hx_mem, by
                simp only [hx1, hx2, hx3, hx4, hx5, hx6, and_self, ite_true]
                exact List.mem_flatMap.mpr ⟨j, List.mem_range.mpr hj,
                  List.mem_append_left _ (by simp only [hwu.1, hulen, and_self, ite_true]; exact List.mem_cons_self)⟩⟩)
              (e ++ (v ++ uv)) (by simp [he, hv, huv, Nat.add_assoc]) (by
                simp only [List.mem_cons, List.mem_append, or_imp, forall_and, forall_eq]
                exact ⟨⟨⟨hg'' _, hx_whenP, (conds_at hP).mpr hcond⟩,
                  (conds_at hQW).mpr hw_conds⟩, (conds_at hQ).mpr hcondu⟩)
              _ (by
                refine List.mem_map.mpr ⟨was1 ++ was2, ?_, rfl⟩
                refine List.mem_flatMap.mpr ⟨was1, hwas1, ?_⟩
                exact List.mem_map.mpr ⟨was2, hwas2, rfl⟩)
              (by
                simp only [List.mem_append, or_imp, forall_and]
                refine ⟨?_, ⟨hcase1, hcase2⟩⟩
                rw [equal_holds (by simpa using hulen), Certificate.at_eval hQ, Certificate.at_eval hP]
                exact hwu.2)
            exact Cond.not_no hobl
          · -- no clobber in target
            intro u hu hlt1 hlt2 hwu
            obtain ⟨j, hj, uv, huv, hcondu, rfl⟩ := memP.mp hu
            simp only [Stmt.event, Access.eval, Cell.mk.injEq] at hwu
            have hulen : (T.getD j default).stmt.write.index.length = a₂.index.length := by
              simpa using congrArg List.length hwu.2
            have hP : (first (c.sizes + (S.getD k default).depth)).Gives (e ++ (v ++ uv)) (e ++ v) := by
              simpa using first_gives (e := e ++ v) (v := uv) (by simp [he, hv])
            have hQ := second_gives (w := uv) he hv
            have hQW := Certificate.mapped_gives (ls := x.loops) he hP
            have hlt1' : earlier ((S.getD x.site default).time_at (e ++ wv))
                ((S.getD j default).time_at (e ++ uv)) = true := hlt1
            have hlt2' : earlier ((S.getD j default).time_at (e ++ uv))
                ((S.getD k default).time_at (e ++ v)) = true := hlt2
            simp only [Site.time_at] at hlt1' hlt2'
            rw [← marks _ _ _ _ hQW, ← marks _ _ _ _ hQ] at hlt1'
            rw [← marks _ _ _ _ hQ, ← marks _ _ _ _ hP] at hlt2'
            obtain ⟨was1, hwas1, hcase1⟩ := cases_holds hlt1'
            obtain ⟨was2, hwas2, hcase2⟩ := cases_holds hlt2'
            have hx_whenP : (x.when.at (first (c.sizes + (S.getD k default).depth))).Holds
                (e ++ (v ++ uv)) := by
              rw [Certificate.cond_at hP]; exact (Certificate.cond_at hp).mp hx_when
            have hobl := hroClob _ (by
              simp only [readNoClobber, ha1, ha2]
              exact List.mem_flatMap.mpr ⟨x, hx_mem, by
                simp only [hx1, hx2, hx3, hx4, hx5, hx6, and_self, ite_true]
                exact List.mem_flatMap.mpr ⟨j, List.mem_range.mpr hj,
                  List.mem_append_right _ (by simp only [hwu.1, hulen, and_self, ite_true]; exact List.mem_cons_self)⟩⟩)
              (e ++ (v ++ uv)) (by simp [he, hv, huv, Nat.add_assoc]) (by
                simp only [List.mem_cons, List.mem_append, or_imp, forall_and, forall_eq]
                exact ⟨⟨⟨hg'' _, hx_whenP, (conds_at hP).mpr hcond⟩,
                  (conds_at hQW).mpr hw_conds⟩, (conds_at hQ).mpr hcondu⟩)
              _ (by
                refine List.mem_map.mpr ⟨was1 ++ was2, ?_, rfl⟩
                refine List.mem_flatMap.mpr ⟨was1, hwas1, ?_⟩
                exact List.mem_map.mpr ⟨was2, hwas2, rfl⟩)
              (by
                simp only [List.mem_append, or_imp, forall_and]
                refine ⟨?_, ⟨hcase1, hcase2⟩⟩
                rw [equal_holds (by simpa using hulen), Certificate.at_eval hQ, Certificate.at_eval hP]
                exact hwu.2)
            exact Cond.not_no hobl
        · exact (Cond.not_no hcond_holds).elim
  · -- finalOk
    intro cell hnot
    constructor
    · -- target never writes a changed cell into a non-scratch array
      intro q hq hwt
      obtain ⟨k, hk, v, _, _, rfl⟩ := memP.mp hq
      by_cases hweq : (S.getD k default).stmt.write = (T.getD k default).stmt.write
      · simp only [Stmt.event] at hwt ⊢; rw [hweq]; exact hwt
      · have hscr := (hsite k hk).2 hweq |>.2.2
        have harr : (T.getD k default).stmt.write.array = cell.array := by
          simpa [Stmt.event, Access.eval] using congrArg Cell.array hwt
        rw [harr, List.contains_eq_mem, decide_eq_true_eq] at hscr
        exact (hnot hscr).elim
    · -- every write moved out of a non-scratch array is later overwritten by an unmoved write
      intro q hq hws
      obtain ⟨k, hk, v, hv, hcond, rfl⟩ := memP.mp hq
      by_cases hweq : (S.getD k default).stmt.write = (T.getD k default).stmt.write
      · exact .inl (by simp only [Stmt.event] at hws ⊢; rw [← hweq]; exact hws)
      · refine .inr ?_
        have harr : (S.getD k default).stmt.write.array = cell.array := by
          simpa [Stmt.event, Access.eval] using congrArg Cell.array hws
        have hns : c.scratch.contains (S.getD k default).stmt.write.array = false := by
          rw [harr, List.contains_eq_mem, decide_eq_false_iff_not]; exact hnot
        have hneq_b : ((S.getD k default).stmt.write == (T.getD k default).stmt.write) = false :=
          beq_false_of_ne hweq
        have hp : (first (c.sizes + (S.getD k default).depth)).Gives (e ++ v) (e ++ v) := by
          simpa using first_gives (e := e ++ v) (v := []) (by simp [he, hv])
        have hov := h5 _ (List.mem_flatMap.mpr ⟨k, List.mem_range.mpr hk, by
          simp only [overwriteObligations, hns, hneq_b, Bool.or_self, Bool.false_eq_true, ite_false]
          exact List.mem_cons_self⟩)
          (e ++ v) (by simp [he, hv]) (by
            simp only [List.mem_cons, forall_eq_or_imp]
            exact ⟨hg'' _, (conds_at hp).mpr hcond⟩) _ List.mem_cons_self (by simp)
        rw [any_holds] at hov
        obtain ⟨_, hx_mem, hholds⟩ := hov
        obtain ⟨x, _, rfl⟩ := List.mem_map.mp hx_mem
        split at hholds
        · rename_i hx
          obtain ⟨hx1, hx2, hx3, hx4, hx5⟩ := hx
          simp only [all_holds, List.mem_cons, List.mem_append, or_imp, forall_and,
            forall_eq, List.not_mem_nil, false_imp_iff, and_true] at hholds
          obtain ⟨⟨⟨_, hx_conds⟩, hx_eq⟩, hx_lt⟩ := hholds
          have hq' := mapped_gives (ls := x.loops) he hp
          let wv := x.loops.map (·.eval (e ++ v))
          have hw_mem : ((S.getD x.site default).time_at (e ++ wv),
              (S.getD x.site default).stmt.event (e ++ wv),
              (T.getD x.site default).stmt.event (e ++ wv)) ∈ pairTrace source target e :=
            memP.mpr ⟨x.site, hx1, wv, by simpa [wv] using hx2, (conds_at hq').mp hx_conds, rfl⟩
          have hw_eq1 : ((S.getD x.site default).stmt.event (e ++ wv)).write = cell := by
            have := (equal_holds (by simpa using hx5)).mp hx_eq
            rw [at_eval hq', at_eval hp] at this
            rw [← hws]
            dsimp only [Stmt.event, Access.eval]
            rw [hx4, this]
          refine ⟨_, hw_mem, sooner hp hq' hx_lt, hw_eq1, by dsimp only [Stmt.event]; rw [← hx3]; exact hw_eq1⟩
        · exact (Cond.not_no hholds).elim

end RemapCert

end Loopty
