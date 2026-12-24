import Program

/-!
A reordering that keeps every conflicting pair in order gives the same memory.

Which pairs have to keep their order, and why a pair does, are two things here.
`same_memory_of` asks for each pair that the two commute or that their order is
kept, and `Legal` takes the pairs that need an order as an argument. Without one
they are the pairs that conflict.
-/

namespace Loopty

variable {V : Type}

/-- Two instances that touch a common cell, at least one of them writing it. -/
def Conflict (x y : Event) : Prop :=
  x.write = y.write ∨ x.write ∈ y.value.reads ∨ y.write ∈ x.value.reads

instance (x y : Event) : Decidable (Conflict x y) := by unfold Conflict; infer_instance

/-! ## Two instances that do not conflict commute -/

theorem Expr.eval_congr (I : Interp V) (m m' : Mem V) (v : Expr Cell Int)
    (h : ∀ c ∈ v.reads, m c = m' c) : v.eval I m = v.eval I m' := by
  induction v with
  | read c => exact h c (by simp [Expr.reads])
  | index | lit => rfl
  | un op a iha => simp only [Expr.eval, iha h]
  | bin op a b iha ihb =>
    simp only [Expr.reads, List.mem_append] at h
    simp only [Expr.eval, iha fun c hc => h c (.inl hc), ihb fun c hc => h c (.inr hc)]
  | tern op a b c iha ihb ihc =>
    simp only [Expr.reads, List.mem_append] at h
    simp only [Expr.eval, iha fun c hc => h c (.inl (.inl hc)),
      ihb fun c hc => h c (.inl (.inr hc)), ihc fun c hc => h c (.inr hc)]

/-- Whichever of the two runs first, the memory after both is the same. -/
def Commute (I : Interp V) (x y : Event) : Prop :=
  ∀ m : Mem V, y.run I (x.run I m) = x.run I (y.run I m)

theorem Event.run_comm (I : Interp V) (x y : Event) (h : ¬ Conflict x y) :
    Commute I x y := by
  intro m
  simp only [Conflict, not_or] at h
  obtain ⟨hw, hxy, hyx⟩ := h
  have hy : y.value.eval I (x.run I m) = y.value.eval I m :=
    Expr.eval_congr I _ _ _ fun c hc => by
      have : c ≠ x.write := fun he => hxy (he ▸ hc)
      simp [Event.run, this]
  have hx : x.value.eval I (y.run I m) = x.value.eval I m :=
    Expr.eval_congr I _ _ _ fun c hc => by
      have : c ≠ y.write := fun he => hyx (he ▸ hc)
      simp [Event.run, this]
  funext c
  by_cases h1 : c = x.write
  · have h2 : c ≠ y.write := fun he => hw (h1.symm.trans he)
    simp only [Event.run] at hx ⊢
    simp [h1, hx, hw]
  · by_cases h2 : c = y.write
    · simp only [Event.run] at hy ⊢
      simp [h2, hy, Ne.symm hw]
    · simp [Event.run, h1, h2]

/-! ## The main theorem, on lists of instances -/

/-- Running the instances of a list from left to right. -/
def runEvents (I : Interp V) (l : List Event) (m : Mem V) : Mem V :=
  l.foldl (fun m x => x.run I m) m

/-- `x` stands before `y` in the list. -/
def Precedes (l : List Event) (x y : Event) : Prop := [x, y].Sublist l

theorem runEvents_move (I : Interp V) (x : Event) (s t : List Event) (m : Mem V)
    (h : ∀ y ∈ s, Commute I x y) :
    runEvents I (s ++ x :: t) m = runEvents I (x :: (s ++ t)) m := by
  induction s generalizing m with
  | nil => rfl
  | cons y s ih =>
    have hy := h y (by simp) m
    have := ih (y.run I m) fun z hz => h z (by simp [hz])
    simp only [runEvents, List.cons_append, List.foldl_cons] at this ⊢
    rw [this, hy]

/-- Two lists with the same instances, none of them twice. If every two instances
    commute or stand in the same order in both, both runs end in the same memory. -/
theorem same_memory_of (I : Interp V) (l₁ l₂ : List Event) (m : Mem V)
    (nodup : l₁.Nodup) (perm : l₁.Perm l₂)
    (order : ∀ x y, Precedes l₁ x y → ¬ Commute I x y → Precedes l₂ x y) :
    runEvents I l₁ m = runEvents I l₂ m := by
  induction l₁ generalizing l₂ m with
  | nil => rw [perm.nil_eq]
  | cons x xs ih =>
    obtain ⟨hx, hxs⟩ := List.nodup_cons.mp nodup
    obtain ⟨s, t, rfl⟩ := List.append_of_mem (perm.mem_iff.mp List.mem_cons_self)
    have nodup₂ := perm.nodup_iff.mp nodup
    have perm' : xs.Perm (s ++ t) := (perm.trans List.perm_middle).cons_inv
    have hst : x ∉ s ++ t := fun h => hx (perm'.mem_iff.mpr h)
    have hs : ∀ y ∈ s, Commute I x y := fun y hy => Classical.byContradiction fun hc => by
      have hyx : y ∈ xs := perm'.mem_iff.mpr (List.mem_append_left _ hy)
      have h := order x y (List.cons_sublist_cons.mpr (List.singleton_sublist.mpr hyx)) hc
      -- `y` is in `s`, so the list would hold `y` twice
      have h2 : ([y] ++ [x, y]).Sublist (s ++ x :: t) := by
        obtain ⟨a, b, hab, ha, hb⟩ := List.sublist_append_iff.mp h
        cases a with
        | cons a as =>
          have : a = x := by simp at hab; exact hab.1.symm
          exact absurd (List.mem_append_left t (this ▸ ha.subset List.mem_cons_self)) hst
        | nil =>
          simp only [List.nil_append] at hab
          exact (List.singleton_sublist.mpr hy).append (hab ▸ hb)
      have := h2.nodup nodup₂
      simp at this
    rw [runEvents_move I x s t m hs]
    refine ih (s ++ t) (x.run I m) hxs perm' fun a b hab hc => ?_
    have h := order a b (hab.cons x) hc
    have ha : a ≠ x := fun e => hx (e ▸ hab.subset (by simp))
    have hb : b ≠ x := fun e => hx (e ▸ hab.subset (by simp))
    have h' := h.filter (fun z => decide (z ≠ x))
    have keep : ∀ l : List Event, x ∉ l → l.filter (fun z => decide (z ≠ x)) = l :=
      fun l hl => List.filter_eq_self.mpr fun z hz => by
        simpa using fun e : z = x => hl (e ▸ hz)
    simp only [List.mem_append, not_or] at hst
    rw [keep [a, b] (by simp [Ne.symm ha, Ne.symm hb]), List.filter_append,
      List.filter_cons_of_neg (by simp), keep s hst.1, keep t hst.2] at h'
    exact h'

/-- Two lists with the same instances, none of them twice. If every conflicting
    pair stands in the same order in both, both runs end in the same memory, from
    every memory and for every meaning of the operations. -/
theorem same_memory (I : Interp V) (l₁ l₂ : List Event) (m : Mem V)
    (nodup : l₁.Nodup) (perm : l₁.Perm l₂)
    (order : ∀ x y, Precedes l₁ x y → Conflict x y → Precedes l₂ x y) :
    runEvents I l₁ m = runEvents I l₂ m :=
  same_memory_of I l₁ l₂ m nodup perm fun x y h hc =>
    order x y h (Classical.byContradiction fun hn => hc (Event.run_comm I x y hn))

/-! ## Running a program is running its instances -/

theorem runAll_eq (I : Interp V) (l : List (Time × Event)) (m : Mem V) :
    runAll I l m = runEvents I (l.map (·.2)) m := by
  simp [runAll, runEvents, List.foldl_map]

theorem runAll_append (I : Interp V) (a b : List (Time × Event)) (m : Mem V) :
    runAll I (a ++ b) m = runAll I b (runAll I a m) := by simp [runAll]

theorem runAll_retime (I : Interp V) (l : List (Time × Event)) (f : Time → Time) (m : Mem V) :
    runAll I (l.map fun p => (f p.1, p.2)) m = runAll I l m := by
  simp [runAll, List.foldl_map]

theorem Code.exec_eq (I : Interp V) (code : Code) (e : Env) (m : Mem V) :
    code.exec I e m = runAll I (code.trace e) m := by
  induction code generalizing e m with
  | skip => rfl
  | seq a b iha ihb =>
    simp only [Code.exec, Code.trace, runAll_append]
    rw [runAll_retime I _ (Step.seq 0 :: ·), runAll_retime I _ (Step.seq 1 :: ·), iha, ihb]
  | loop par lo hi body ih =>
    simp only [Code.exec, Code.trace]
    generalize span (lo.eval e) (hi.eval e) = l
    induction l generalizing m with
    | nil => rfl
    | cons i l ihl =>
      rw [List.foldl_cons, ihl, List.flatMap_cons, runAll_append,
        runAll_retime I _ ((if par then Step.par i else Step.seq i) :: ·), ih]
  | guard c body ih =>
    simp only [Code.exec, Code.trace]
    split
    · exact ih e m
    · rfl
  | assign s => rfl

/-! ## The order of the source -/

def Step.value : Step → Int
  | .seq k | .par k => k

/-- The order in which `exec` runs the instances, parallel loops included. -/
def earlier : Time → Time → Bool
  | a :: s, b :: t =>
      decide (a.value < b.value) || (decide (a.value = b.value) && earlier s t)
  | _, _ => false

theorem earlier_nil {t : Time} : earlier [] t = false := rfl

theorem earlier_cons {a b : Step} {s t : Time} : earlier (a :: s) (b :: t) = true ↔
    a.value < b.value ∨ a.value = b.value ∧ earlier s t = true := by
  simp only [earlier, Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq]

theorem not_before_of_earlier {s t : Time} (h : earlier s t = true) : before t s = false := by
  induction s generalizing t with
  | nil => simp [earlier] at h
  | cons a s ih =>
    cases t with
    | nil => simp [earlier] at h
    | cons b t =>
      rw [earlier_cons] at h
      cases a <;> cases b <;>
        simp only [before, Step.value, Bool.or_eq_false_iff, Bool.and_eq_false_iff,
          decide_eq_false_iff_not] at h ⊢ <;>
        rcases h with h | ⟨h, h'⟩ <;> first | omega | skip
      · exact ⟨by omega, .inr (ih h')⟩
      · exact .inr (ih h')

theorem earlier_asymm {s t : Time} (h₁ : earlier s t = true) (h₂ : earlier t s = true) :
    False := by
  induction s generalizing t with
  | nil => simp [earlier] at h₁
  | cons a s ih =>
    cases t with
    | nil => simp [earlier] at h₁
    | cons b t =>
      rw [earlier_cons] at h₁ h₂
      rcases h₁ with h₁ | ⟨h₁, h₁'⟩ <;> rcases h₂ with h₂ | ⟨h₂, h₂'⟩ <;>
        first | omega | exact ih h₁' h₂'

theorem span_pairwise (lo hi : Int) : (span lo hi).Pairwise (· < ·) := by
  refine List.pairwise_map.mpr (List.pairwise_lt_range.imp fun h => ?_)
  simp only [Int.ofNat_eq_natCast]; omega

theorem mem_span {lo hi i : Int} : i ∈ span lo hi ↔ lo ≤ i ∧ i < hi := by
  simp only [span, List.mem_map, List.mem_range, Int.ofNat_eq_natCast]
  exact ⟨fun ⟨k, hk, e⟩ => by omega, fun h => ⟨(i - lo).toNat, by omega, by omega⟩⟩

theorem Code.trace_earlier (code : Code) (e : Env) :
    (code.trace e).Pairwise fun p q => earlier p.1 q.1 = true := by
  induction code generalizing e with
  | skip => exact .nil
  | seq a b iha ihb =>
    refine List.pairwise_append.mpr
      ⟨List.pairwise_map.mpr ((iha e).imp ?_), List.pairwise_map.mpr ((ihb e).imp ?_), ?_⟩
    · intro p q h; simp [earlier, h]
    · intro p q h; simp [earlier, h]
    · intro p hp q hq
      obtain ⟨p', _, rfl⟩ := List.mem_map.mp hp
      obtain ⟨q', _, rfl⟩ := List.mem_map.mp hq
      simp [earlier, Step.value]
  | loop par lo hi body ih =>
    refine List.pairwise_flatMap.mpr
      ⟨fun i _ => List.pairwise_map.mpr ((ih _).imp ?_), (span_pairwise _ _).imp ?_⟩
    · intro p q h; simp [earlier, h]
    · intro i j hij p hp q hq
      obtain ⟨p', _, rfl⟩ := List.mem_map.mp hp
      obtain ⟨q', _, rfl⟩ := List.mem_map.mp hq
      cases par <;> simp [earlier, Step.value, hij]
  | guard c body ih =>
    simp only [Code.trace]
    split
    · exact ih e
    · exact .nil
  | assign s => simp [Code.trace]

/-- The order a program is written in is one of the orders it allows. -/
theorem Code.trace_linearisation (code : Code) (e : Env) :
    Linearisation code e (code.trace e) :=
  ⟨.refl _, (code.trace_earlier e).imp not_before_of_earlier⟩

/-! ## Legal reorderings -/

/-- The conditions on two programs, one instance or one pair at a time. They hold
    at one choice of the sizes `e`, which may be a variable. `Needed` says which
    pairs have to keep their order. -/
structure Legal (source target : Code) (e : Env)
    (Needed : Event → Event → Prop := Conflict) : Prop where
  source_nodup : ((source.trace e).map (·.2)).Nodup
  target_nodup : ((target.trace e).map (·.2)).Nodup
  same : ∀ x, x ∈ (source.trace e).map (·.2) ↔ x ∈ (target.trace e).map (·.2)
  order : ∀ p ∈ source.trace e, ∀ q ∈ source.trace e,
    earlier p.1 q.1 = true → Needed p.2 q.2 →
    ∀ p' ∈ target.trace e, ∀ q' ∈ target.trace e, p'.2 = p.2 → q'.2 = q.2 →
      before p'.1 q'.1 = true

/-- No instance runs twice, when two instances at different times always differ. -/
theorem Code.trace_nodup {code : Code} {e : Env}
    (h : ∀ p ∈ code.trace e, ∀ q ∈ code.trace e, earlier p.1 q.1 = true → p.2 ≠ q.2) :
    ((code.trace e).map (·.2)).Nodup :=
  List.pairwise_map.mpr <| (code.trace_earlier e).imp_of_mem fun hp hq => h _ hp _ hq

theorem perm_of_nodup {l₁ l₂ : List Event} (h₁ : l₁.Nodup) (h₂ : l₂.Nodup)
    (h : ∀ x, x ∈ l₁ ↔ x ∈ l₂) : l₁.Perm l₂ := by
  induction l₁ generalizing l₂ with
  | nil =>
    have : l₂ = [] := List.eq_nil_iff_forall_not_mem.mpr fun x hx => by simpa using (h x).mpr hx
    exact this ▸ .refl _
  | cons a l ih =>
    obtain ⟨ha, hl⟩ := List.nodup_cons.mp h₁
    have ha₂ := (h a).mp List.mem_cons_self
    refine ((ih hl (h₂.erase a) fun x => ?_).cons a).trans (List.perm_cons_erase ha₂).symm
    rw [h₂.mem_erase_iff]
    constructor
    · exact fun hx => ⟨fun e => ha (e ▸ hx), (h x).mp (List.mem_cons_of_mem _ hx)⟩
    · intro ⟨hne, hx⟩
      exact (List.mem_cons.mp ((h x).mpr hx)).resolve_left hne

theorem precedes_or {l : List (Time × Event)} {p q : Time × Event}
    (hp : p ∈ l) (hq : q ∈ l) (hne : p ≠ q) : [p, q].Sublist l ∨ [q, p].Sublist l := by
  induction l with
  | nil => simp at hp
  | cons a l ih =>
    rcases List.mem_cons.mp hp with rfl | hp' <;> rcases List.mem_cons.mp hq with rfl | hq'
    · exact absurd rfl hne
    · exact .inl (List.cons_sublist_cons.mpr (List.singleton_sublist.mpr hq'))
    · exact .inr (List.cons_sublist_cons.mpr (List.singleton_sublist.mpr hp'))
    · exact (ih hp' hq').imp (.cons a) (.cons a)

theorem sublist_pair {l : List (Time × Event)} {x y : Event}
    (h : [x, y].Sublist (l.map (·.2))) : ∃ p q, [p, q].Sublist l ∧ p.2 = x ∧ q.2 = y := by
  obtain ⟨pq, hpq, e⟩ := List.sublist_map_iff.mp h
  cases pq with
  | nil => simp at e
  | cons p r =>
    cases r with
    | nil => simp at e
    | cons q r =>
      cases r with
      | nil =>
        simp only [List.map_cons, List.map_nil, List.cons.injEq, and_true] at e
        exact ⟨p, q, hpq, e.1.symm, e.2.symm⟩
      | cons => simp at e

/-- Every way the target may run ends in the memory the source ends in, for a meaning
    of the operations in which the pairs that need no order commute. -/
theorem Legal.same_memory_of {source target : Code} {e : Env}
    {Needed : Event → Event → Prop} (h : Legal source target e Needed) (I : Interp V)
    (free : ∀ x y, ¬ Needed x y → Commute I x y)
    {l : List (Time × Event)} (hl : Linearisation target e l) (m : Mem V) :
    runAll I l m = source.exec I e m := by
  rw [Code.exec_eq, runAll_eq, runAll_eq]
  have perm := perm_of_nodup h.source_nodup h.target_nodup h.same
  refine (Loopty.same_memory_of I _ _ m h.source_nodup
    (perm.trans (hl.perm.map (·.2)).symm) fun x y hxy hc => ?_).symm
  obtain ⟨p, q, hpq, rfl, rfl⟩ := sublist_pair hxy
  have hp : p ∈ source.trace e := hpq.subset (by simp)
  have hq : q ∈ source.trace e := hpq.subset (by simp)
  have hlt : earlier p.1 q.1 = true := by simpa using (source.trace_earlier e).sublist hpq
  have hne : p.2 ≠ q.2 := by simpa using hxy.nodup h.source_nodup
  obtain ⟨p', hp', ep⟩ := List.mem_map.mp ((h.same p.2).mp (List.mem_map_of_mem hp))
  obtain ⟨q', hq', eq⟩ := List.mem_map.mp ((h.same q.2).mp (List.mem_map_of_mem hq))
  have hb := h.order p hp q hq hlt (Classical.byContradiction fun hn => hc (free _ _ hn))
    p' hp' q' hq' ep eq
  have hne' : p' ≠ q' := fun e => hne (ep ▸ eq ▸ congrArg _ e)
  rcases precedes_or (hl.perm.mem_iff.mpr hp') (hl.perm.mem_iff.mpr hq') hne' with hs | hs
  · simpa [Precedes, ep, eq] using hs.map (·.2)
  · have := hl.order.sublist hs
    simp [hb] at this

/-- Every way the target may run ends in the memory the source ends in, from
    every memory and for every meaning of the operations. -/
theorem Legal.same_memory {source target : Code} {e : Env} (h : Legal source target e)
    (I : Interp V) {l : List (Time × Event)} (hl : Linearisation target e l) (m : Mem V) :
    runAll I l m = source.exec I e m :=
  h.same_memory_of I (Event.run_comm I) hl m

/-- In particular the target may run as it is written. -/
theorem Legal.same_exec {source target : Code} {e : Env} (h : Legal source target e)
    (I : Interp V) (m : Mem V) : target.exec I e m = source.exec I e m := by
  rw [Code.exec_eq I target]
  exact h.same_memory I (target.trace_linearisation e) m

/-! ## Scratch arrays -/

/-- Every read of a scratch cell comes after a write to it. `done` holds the cells
    already written. -/
def settled (scratch : List String) (done : List Cell) : List Event → Bool
  | [] => true
  | x :: xs =>
      x.value.reads.all (fun c => !scratch.contains c.array || done.contains c) &&
      settled scratch (x.write :: done) xs

theorem settled_agree (I : Interp V) (scratch : List String) (l : List Event)
    (done : List Cell) (m m' : Mem V) (h : settled scratch done l = true)
    (hm : ∀ c, c.array ∉ scratch ∨ c ∈ done → m c = m' c) :
    ∀ c, c.array ∉ scratch → runEvents I l m c = runEvents I l m' c := by
  induction l generalizing done m m' with
  | nil => exact fun c hc => hm c (.inl hc)
  | cons x xs ih =>
    obtain ⟨hx, hxs⟩ := Bool.and_eq_true_iff.mp h
    have hv : x.value.eval I m = x.value.eval I m' :=
      Expr.eval_congr I _ _ _ fun c hc => by
        have := List.all_eq_true.mp hx c hc
        exact hm c (by simpa using this)
    refine ih (x.write :: done) _ _ hxs fun c hc => ?_
    by_cases hw : c = x.write
    · simp [Event.run, hw, hv]
    · simpa [Event.run, hw] using hm c (hc.imp_right fun h => (List.mem_cons.mp h).resolve_left hw)

/-! ## The checker -/

/-- The source's instances, in its order, each with its time in the target. -/
def pair (target : List (Time × Event)) : List (Time × Event) → Option (List (Time × Event))
  | [] => some []
  | p :: ps =>
    match target.find? (fun q => decide (q.2 = p.2)), pair target ps with
    | some q, some qs => some (q :: qs)
    | _, _ => none

/-- Every later instance that conflicts with an earlier one follows it. -/
def ordered : List (Time × Event) → Bool
  | [] => true
  | p :: ps =>
      ps.all (fun q => !decide (Conflict p.2 q.2) || before p.1 q.1) && ordered ps

def checkCode (source target : Code) (e : Env) : Bool :=
  let xs := source.trace e
  let ys := target.trace e
  decide (xs.map (·.2)).Nodup && decide (ys.map (·.2)).Nodup &&
    decide (ys.length = xs.length) &&
    match pair ys xs with
    | some zs => ordered zs
    | none => false

theorem pair_sound {target source zs : List (Time × Event)} (h : pair target source = some zs) :
    zs.map (·.2) = source.map (·.2) ∧ ∀ q ∈ zs, q ∈ target := by
  induction source generalizing zs with
  | nil => simp only [pair, Option.some.injEq] at h; subst h; simp
  | cons p ps ih =>
    simp only [pair] at h
    split at h
    · rename_i q qs hq hqs
      obtain ⟨hm, ht⟩ := ih hqs
      simp only [Option.some.injEq] at h
      subst h
      have : q.2 = p.2 := by simpa using List.find?_some hq
      refine ⟨by simp [hm, this], fun r hr => ?_⟩
      rcases List.mem_cons.mp hr with rfl | hr
      · exact List.mem_of_find?_eq_some hq
      · exact ht r hr
    · simp at h

theorem ordered_sound {l : List (Time × Event)} (h : ordered l = true) :
    l.Pairwise fun p q => Conflict p.2 q.2 → before p.1 q.1 = true := by
  induction l with
  | nil => exact .nil
  | cons p ps ih =>
    obtain ⟨head, tail⟩ := Bool.and_eq_true_iff.mp h
    refine .cons (fun q hq hc => ?_) (ih tail)
    simpa [hc] using List.all_eq_true.mp head q hq

theorem mem_of_nodup_length {l₁ l₂ : List Event} (h₁ : l₁.Nodup) (h : ∀ x ∈ l₁, x ∈ l₂)
    (len : l₂.length = l₁.length) : ∀ x ∈ l₂, x ∈ l₁ := by
  induction l₁ generalizing l₂ with
  | nil => simp [List.eq_nil_of_length_eq_zero len]
  | cons a l ih =>
    obtain ⟨ha, hl⟩ := List.nodup_cons.mp h₁
    have ha₂ := h a List.mem_cons_self
    have hp := List.perm_cons_erase ha₂
    have len' : (l₂.erase a).length = l.length := by
      have := hp.length_eq
      simp only [List.length_cons] at this len
      omega
    have sub : ∀ x ∈ l, x ∈ l₂.erase a := fun x hx =>
      (List.mem_erase_of_ne fun e : x = a => ha (e ▸ hx)).mpr (h x (List.mem_cons_of_mem _ hx))
    intro x hx
    rcases List.mem_cons.mp (hp.mem_iff.mp hx) with rfl | hx
    · exact List.mem_cons_self
    · exact List.mem_cons_of_mem _ (ih hl sub len' x hx)

/-- In a list without a repeated instance, an instance has one time. -/
theorem time_unique {l : List (Time × Event)} (h : (l.map (·.2)).Nodup) {p q : Time × Event}
    (hp : p ∈ l) (hq : q ∈ l) (e : p.2 = q.2) : p = q := by
  by_cases hne : p = q
  · exact hne
  · rcases precedes_or hp hq hne with hs | hs
    · simpa [e] using (hs.map (·.2)).nodup h
    · simpa [e] using (hs.map (·.2)).nodup h

theorem checkCode_sound {source target : Code} {e : Env}
    (h : checkCode source target e = true) : Legal source target e := by
  simp only [checkCode, Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨⟨hs, ht⟩, hlen⟩, h⟩ := h
  split at h
  next zs hz =>
    obtain ⟨hzs, hzt⟩ := pair_sound hz
    have fwd : ∀ x ∈ (source.trace e).map (·.2), x ∈ (target.trace e).map (·.2) := by
      intro x hx
      rw [← hzs] at hx
      obtain ⟨q, hq, rfl⟩ := List.mem_map.mp hx
      exact List.mem_map_of_mem (hzt q hq)
    have bwd := mem_of_nodup_length hs fwd (by simpa using hlen)
    refine ⟨hs, ht, fun x => ⟨fwd x, bwd x⟩, ?_⟩
    intro p hp q hq hlt hc p' hp' q' hq' ep eq
    have hne : p ≠ q := fun e => earlier_asymm hlt (e ▸ hlt)
    have hsub : [p, q].Sublist (source.trace e) := by
      rcases precedes_or hp hq hne with hs' | hs'
      · exact hs'
      · exact (earlier_asymm hlt (by simpa using (source.trace_earlier e).sublist hs')).elim
    obtain ⟨a, b, hab, ea, eb⟩ := sublist_pair (l := zs) (by rw [hzs]; exact hsub.map (·.2))
    have hb : Conflict a.2 b.2 → before a.1 b.1 = true := by
      simpa using (ordered_sound h).sublist hab
    have ha' : p' = a := time_unique ht hp' (hzt a (hab.subset (by simp))) (ep.trans ea.symm)
    have hb' : q' = b := time_unique ht hq' (hzt b (hab.subset (by simp))) (eq.trans eb.symm)
    rw [ha', hb']
    exact hb (ea ▸ eb ▸ hc)
  next => cases h

/-- Whether the target may replace the source at the sizes `e`. The two name the
    same scratch arrays, and the source writes a scratch cell before it reads it. -/
def check (source target : Kernel) (e : Env) : Bool :=
  decide (source.scratch = target.scratch) &&
    settled source.scratch [] ((source.code.trace e).map (·.2)) &&
    checkCode source.code target.code e

/-- An accepted target leaves the same memory as the source, however its parallel
    loops are interleaved. The two may start from different scratch. -/
theorem check_sound {source target : Kernel} {e : Env} (h : check source target e = true)
    (I : Interp V) {l : List (Time × Event)} (hl : Linearisation target.code e l)
    {m m' : Mem V} (hm : source.Agree m m') :
    source.Agree (runAll I l m) (source.code.exec I e m') := by
  simp only [check, Bool.and_eq_true] at h
  obtain ⟨⟨_, hs⟩, hc⟩ := h
  intro c hc'
  rw [(checkCode_sound hc).same_memory I hl m, Code.exec_eq, Code.exec_eq, runAll_eq, runAll_eq]
  exact settled_agree I source.scratch _ [] m m' hs
    (fun c h => hm c (by simpa using h)) c hc'

end Loopty
