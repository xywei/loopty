import Within
import Judge

/-!
From a kernel and its inputs to an interval for each result.

`givesWithin` is a calculation that Lean's kernel carries out. Where it says `true`,
every run of the kernel lands in the intervals, in any order that `Reorders` allows.
-/

namespace Loopty

/-! ## Two meanings of a kernel, side by side -/

/-- The operations of `I` and `J` keep the relation `R`. -/
structure Follows {V W : Type} (R : V → W → Prop) (I : Interp V) (J : Interp W) : Prop where
  index i : R (I.index i) (J.index i)
  lit t : R (I.lit t) (J.lit t)
  un op {a a'} : R a a' → R (I.un op a) (J.un op a')
  bin op {a a' b b'} : R a a' → R b b' → R (I.bin op a b) (J.bin op a' b')
  tern op {a a' b b' c c'} : R a a' → R b b' → R c c' → R (I.tern op a b c) (J.tern op a' b' c')
  store n {a a'} : R a a' → R (I.store n a) (J.store n a')

section
variable {V W : Type} {R : V → W → Prop} {I : Interp V} {J : Interp W}

theorem Follows.eval (h : Follows R I J) {m : Mem V} {m' : Mem W} (hm : ∀ c, R (m c) (m' c))
    (v : Expr Cell Int) : R (v.eval I m) (v.eval J m') := by
  induction v with
  | read c => exact hm c
  | index i => exact h.index i
  | lit t => exact h.lit t
  | un op a iha => exact h.un op iha
  | bin op a b iha ihb => exact h.bin op iha ihb
  | tern op a b c iha ihb ihc => exact h.tern op iha ihb ihc

theorem Follows.exec (h : Follows R I J) (code : Code) (e : Env) {m : Mem V} {m' : Mem W}
    (hm : ∀ c, R (m c) (m' c)) : ∀ c, R (code.exec I e m c) (code.exec J e m' c) := by
  induction code generalizing e m m' with
  | skip => exact hm
  | seq a b iha ihb => exact ihb e (iha e hm)
  | guard c body ih =>
    simp only [Code.exec]
    split
    · exact ih e hm
    · exact hm
  | assign s =>
    intro c
    simp only [Code.exec, Event.run]
    split
    · exact h.store _ (h.eval hm _)
    · exact hm c
  | loop p lo hi body ih =>
    simp only [Code.exec]
    generalize span (lo.eval e) (hi.eval e) = l
    induction l generalizing m m' with
    | nil => exact hm
    | cons i l ihl => exact ihl (ih _ hm)

theorem start_follows {V W : Type} {R : V → W → Prop} {make : Int → Int → V}
    {make' : Int → Int → W} (h : ∀ n e, R (make n e) (make' n e)) (inputs : List Input) (c : Cell) :
    (∃ v w, start make inputs c = some v ∧ start make' inputs c = some w ∧ R v w) ∨
      (start make inputs c = none ∧ start make' inputs c = none) := by
  have cells : ∀ a : Input, ∃ l : List (Cell × Int),
      a.cells make = l.map (fun p => (p.1, make p.2 a.step)) ∧
      a.cells make' = l.map (fun p => (p.1, make' p.2 a.step)) := fun a =>
    ⟨((subscripts a.shape).zip a.entries).map fun p => (⟨a.name, p.1⟩, p.2), by
      simp [Input.cells, Function.comp_def], by simp [Input.cells, Function.comp_def]⟩
  let Both : Option V → Option W → Prop := fun a b =>
    (∃ v w, a = some v ∧ b = some w ∧ R v w) ∨ (a = none ∧ b = none)
  have fold : ∀ (s : Int) (l : List (Cell × Int)) (m : Mem (Option V)) (m' : Mem (Option W)),
      (∀ c, Both (m c) (m' c)) → ∀ c, Both
        ((l.map fun p => (p.1, make p.2 s)).foldl (fun m p c => if c = p.1 then some p.2 else m c) m c)
        ((l.map fun p => (p.1, make' p.2 s)).foldl (fun m p c => if c = p.1 then some p.2 else m c)
          m' c) := by
    intro s l
    induction l with
    | nil => intro m m' h; exact h
    | cons p l ih =>
      intro m m' hm
      apply ih
      intro c
      by_cases hc : c = p.1
      · simp only [hc, if_true]; exact .inl ⟨_, _, rfl, rfl, h ..⟩
      · simp only [hc, if_false]; exact hm c
  have all : ∀ (l : List Input) (m : Mem (Option V)) (m' : Mem (Option W)),
      (∀ c, Both (m c) (m' c)) → ∀ c, Both
        ((l.flatMap (·.cells make)).foldl (fun m p c => if c = p.1 then some p.2 else m c) m c)
        ((l.flatMap (·.cells make')).foldl (fun m p c => if c = p.1 then some p.2 else m c)
          m' c) := by
    intro l
    induction l with
    | nil => intro m m' h; exact h
    | cons a l ih =>
      intro m m' hm
      simp only [List.flatMap_cons, List.foldl_append]
      apply ih
      obtain ⟨l, h1, h2⟩ := cells a
      rw [h1, h2]
      exact fold _ l m m' hm
  exact all inputs _ _ (fun _ => .inr ⟨rfl, rfl⟩) c

end

/-! ## The kernel's operations on centers and shapes -/

def surrounded (p : Nat) (literals : Literals) : Interp (Option Around) where
  index i := some (.number p i 0)
  lit text := (literals.lookup text).map fun v => .number p v.1 v.2
  un op a := a.bind fun a =>
    if op = "-" then some a.neg else if op = "sqrt" then a.sqrt p else none
  bin op a b :=
    if op = "cast" then a else a.bind fun a => b.bind fun b =>
    if op = "+" then some (a.add p b) else
    if op = "*" then some (a.mul p b) else
    if op = "-" then some (a.add p b.neg) else
    if op = "/" then a.div p b else none
  tern _ _ _ _ := none
  store _ v := v

/-- Where the second has a center, the first is a calculation with that center. -/
def Has (p : Nat) (c : Option Work) (a : Option Around) : Prop :=
  ∀ x, a = some x → ∃ w, c = some w ∧ w.around p = some x

theorem surrounded_follows (p : Nat) (literals : Literals) :
    Follows (Has p) (planned literals) (surrounded p literals) where
  index i := fun x h => ⟨_, rfl, h⟩
  lit t := fun x h => by
    obtain ⟨v, hv, rfl⟩ := Option.map_eq_some_iff.mp h
    exact ⟨.number v.1 v.2, by simp [planned, hv], rfl⟩
  un op _ _ ha := fun x h => by
    obtain ⟨y, hy, h1⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨w, rfl, hw⟩ := ha y hy
    simp only [planned, Option.bind_some]
    split at h1
    · rename_i h2
      simp only [h2, if_true]
      exact ⟨_, rfl, by simpa [Work.around, hw] using h1⟩
    · rename_i h2
      split at h1
      · rename_i h3
        simp only [h2, h3, if_true, if_false]
        exact ⟨_, rfl, by simpa [Work.around, hw] using h1⟩
      · cases h1
  bin op _ _ _ _ ha hb := fun x h => by
    by_cases hc : op = "cast"
    · simp only [surrounded, planned, hc, if_true] at h ⊢
      exact ha x h
    · simp only [surrounded, planned, hc, if_false] at h ⊢
      obtain ⟨y, hy, h1⟩ := Option.bind_eq_some_iff.mp h
      obtain ⟨z, hz, h2⟩ := Option.bind_eq_some_iff.mp h1
      obtain ⟨w, rfl, hw⟩ := ha y hy
      obtain ⟨w', rfl, hw'⟩ := hb z hz
      simp only [Option.bind_some]
      repeat' split at h2
      all_goals first
        | (cases h2; done)
        | (simp only [*, if_true]
           exact ⟨_, rfl, by simpa [Work.around, hw, hw'] using h2⟩)
  tern _ _ _ _ _ _ _ _ _ _ := fun _ h => by cases h
  store _ _ _ h := h

/-! ## The check -/

def Shape.now : Now Shape where
  run s k := match s with
    | .zero => k .zero
    | .one => k .one
    | .leaf s r => Now.rat.run s fun s => Now.rat.run r fun r => k (.leaf s r)
    | .sum s n r => Now.rat.run s fun s => Now.nat.run n fun n => Now.rat.run r fun r =>
      k (.sum s n r)
    | .prod s n r => Now.rat.run s fun s => Now.nat.run n fun n => Now.rat.run r fun r =>
      k (.prod s n r)
  eq s k := by cases s <;> simp [Now.eq]

def Around.now : Now Around where
  run a k := Now.rat.run a.center fun c => Shape.now.run a.shape fun s => k ⟨c, s⟩
  eq a k := by simp [Now.eq]

noncomputable def givesWithin (p : Nat) (k : Kernel) (sizes : Env) (literals : Literals)
    (inputs : List Input) (results : List Bounds) : Bool :=
  decide (0 < p) && afterwards (surrounded p literals) Around.now.option k.code sizes
    ((inputs.flatMap (·.cells (Around.number p))).map fun q => (q.1, some q.2))
    fun m => results.all fun q => match m q.1 with
      | some a => decide (q.2.1 ≤ a.center - a.radius p) &&
          decide (a.center + a.radius p ≤ q.2.2)
      | none => false

theorem givesWithin_sound {p : Nat} {k : Kernel} {sizes : Env} {literals : Literals}
    {inputs : List Input} {results : List Bounds}
    (h : givesWithin p k sizes literals inputs results = true) :
    k.GivesWithin p sizes literals inputs results := by
  rw [givesWithin, Bool.and_eq_true, decide_eq_true_eq, afterwards_eq, fill_start,
    List.all_eq_true] at h
  obtain ⟨hp, h⟩ := h
  intro q hq
  have h := h q hq
  have begins : ∀ c, Has p (start Work.number inputs c) (start (Around.number p) inputs c) := by
    intro c x hx
    rcases start_follows (R := fun (w : Work) a => w.around p = some a)
      (make := Work.number)
      (make' := Around.number p) (fun _ _ => rfl) inputs c with ⟨v, w, hv, hw, h⟩ | ⟨-, hw⟩
    · rw [hw] at hx; obtain rfl := Option.some.inj hx; exact ⟨v, hv, h⟩
    · rw [hw] at hx; cases hx
  have all := (surrounded_follows p literals).exec k.code sizes begins q.1
  split at h
  · rename_i a ha
    obtain ⟨c, hc, hca⟩ := all a ha
    refine ⟨c, hc, fun c' hr r hrun => ?_⟩
    have := enclosed hp hca hr hrun
    simp only [Bool.and_eq_true, decide_eq_true_eq] at h
    exact ⟨Rat.le_trans h.1 this.1, Rat.le_trans this.2 h.2⟩
  · cases h

end Loopty
