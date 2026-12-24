import Reorder

/-!
Three steps that change more than an order.

A sum may be added up in another order where the arithmetic is exact. A statement may
be left out where nothing reads what it stores. And a sum that is added up in a
scratch cell and then stored may be added up in the cell where it is stored. Each has
its theorem here, and `Certificate.lean` uses them.
-/

namespace Loopty

variable {V : Type}

/-! ## The variables a program uses -/

deriving instance DecidableEq for Ix
deriving instance DecidableEq for Access

def Ix.scoped (n : Nat) : Ix → Bool
  | var k => k < n
  | const _ => true
  | add a b | min a b | max a b => a.scoped n && b.scoped n
  | mul _ a | div a _ | mod a _ => a.scoped n

def Cond.scoped (n : Nat) : Cond → Bool
  | le a b | eq a b => a.scoped n && b.scoped n
  | and p q | or p q => p.scoped n && q.scoped n
  | not p => p.scoped n

/-- Bounds and guards use only the sizes and the loops around them. -/
def Code.scoped : Code → Nat → Bool
  | skip, _ | assign _, _ => true
  | seq a b, n => a.scoped n && b.scoped n
  | loop _ lo hi body, n => lo.scoped n && hi.scoped n && body.scoped (n + 1)
  | guard c body, n => c.scoped n && body.scoped n

theorem Ix.eval_scoped {e v : Env} {a : Ix} (h : a.scoped e.length = true) :
    a.eval (e ++ v) = a.eval e := by
  induction a with
  | var k =>
    simp only [Ix.scoped, decide_eq_true_eq] at h
    simp [Ix.eval, List.getD_eq_getElem?_getD, List.getElem?_append_left h]
  | const => rfl
  | add _ _ iha ihb | min _ _ iha ihb | max _ _ iha ihb =>
    simp only [Ix.scoped, Bool.and_eq_true] at h
    simp only [Ix.eval, iha h.1, ihb h.2]
  | mul _ _ ih | div _ _ ih | mod _ _ ih => simp only [Ix.eval, ih h]

theorem Cond.eval_scoped {e v : Env} {c : Cond} (h : c.scoped e.length = true) :
    c.eval (e ++ v) = c.eval e := by
  induction c with
  | le | eq =>
    simp only [Cond.scoped, Bool.and_eq_true] at h
    simp only [Cond.eval, Ix.eval_scoped h.1, Ix.eval_scoped h.2]
  | and _ _ iha ihb | or _ _ iha ihb =>
    simp only [Cond.scoped, Bool.and_eq_true] at h
    simp only [Cond.eval, iha h.1, ihb h.2]
  | not _ ih => simp only [Cond.eval, ih h]

/-! ## Exact sums -/

/-- The sums kept in `array` are exact: a sum may be regrouped, its terms may be
    exchanged, and the array holds every value as it is. Real numbers have this, and so
    do integers that wrap around. Floating-point numbers do not. -/
structure Exact (I : Interp V) (array : String) : Prop where
  assoc : ∀ a b c, I.bin "+" (I.bin "+" a b) c = I.bin "+" a (I.bin "+" b c)
  comm : ∀ a b, I.bin "+" a b = I.bin "+" b a
  zero : ∀ a, I.bin "+" a (I.index 0) = a
  stored : ∀ a, I.store array a = a

/-- An instance that adds a term to the cell it writes: `c := c + term`. -/
def Event.adds (x : Event) : Bool :=
  match x.value with
  | .bin op (.read c) term => op = "+" && c = x.write && !term.reads.contains x.write
  | _ => false

theorem Event.adds_run {x : Event} (h : x.adds = true) (I : Interp V) :
    ∃ term : Expr Cell Int, x.write ∉ term.reads ∧ ∀ m : Mem V, x.run I m = fun c =>
      if c = x.write then I.store x.write.array (I.bin "+" (m x.write) (term.eval I m))
      else m c := by
  unfold Event.adds at h
  split at h
  · rename_i op c term hv
    simp only [Bool.and_eq_true, decide_eq_true_eq, Bool.not_eq_true', List.contains_eq_mem,
      decide_eq_false_iff_not] at h
    obtain ⟨⟨rfl, rfl⟩, ht⟩ := h
    exact ⟨term, ht, fun m => by funext c; simp only [Event.run, hv, Expr.eval]⟩
  · cases h

/-- Two terms may be added to one cell in either order. -/
theorem Event.adds_commute {x y : Event} (hx : x.adds = true) (hy : y.adds = true)
    (same : x.write = y.write) {I : Interp V} (exact : Exact I x.write.array) :
    Commute I x y := by
  intro m
  obtain ⟨a, ha, hxr⟩ := Event.adds_run hx I
  obtain ⟨b, hb, hyr⟩ := Event.adds_run hy I
  rw [← same] at hb hyr
  have keep : ∀ (v : Expr Cell Int) (m m' : Mem V), x.write ∉ v.reads →
      (∀ c, c ≠ x.write → m c = m' c) → v.eval I m = v.eval I m' := fun v m m' hv h =>
    Expr.eval_congr I _ _ _ fun c hc => h c fun e => hv (e ▸ hc)
  rw [hyr, hxr, hxr, hyr]
  funext c
  by_cases hc : c = x.write
  · simp only [hc, if_true, exact.stored]
    have h1 := fun v => keep b (fun c => if c = x.write then v else m c) m hb
      fun c h => if_neg h
    have h2 := fun v => keep a (fun c => if c = x.write then v else m c) m ha
      fun c h => if_neg h
    rw [h1, h2, exact.assoc, exact.assoc, exact.comm (a.eval I m)]
  · simp [hc]

/-- The pairs that have to keep their order when the sums kept in `sums` are exact: those
    that conflict, except two instances that add to one of these cells. -/
def Needed (sums : List String) (x y : Event) : Prop :=
  Conflict x y ∧
    ¬ (x.write.array ∈ sums ∧ x.adds = true ∧ y.adds = true ∧ x.write = y.write)

theorem Needed.free {sums : List String} {I : Interp V} (exact : ∀ a ∈ sums, Exact I a)
    (x y : Event) (h : ¬ Needed sums x y) : Commute I x y := by
  by_cases hc : Conflict x y
  · obtain ⟨ha, hx, hy, hw⟩ := Classical.byContradiction fun hn => h ⟨hc, hn⟩
    exact Event.adds_commute hx hy hw (exact _ ha)
  · exact Event.run_comm I x y hc

/-! ## Memory, except for some arrays -/

/-- Equal in every cell of the other arrays. -/
def Mem.Same (but : List String) (m m' : Mem V) : Prop :=
  ∀ c : Cell, c.array ∉ but → m c = m' c

/-! ## A statement whose values nobody reads -/

/-- The program without the assignments that have these labels. -/
def Code.without (gone : List Nat) : Code → Code
  | skip => .skip
  | seq a b => .seq (a.without gone) (b.without gone)
  | loop parallel lo hi body => .loop parallel lo hi (body.without gone)
  | guard c body => .guard c (body.without gone)
  | assign s => if gone.contains s.label then .skip else .assign s

theorem Code.trace_without (gone : List Nat) (code : Code) (e : Env) :
    (code.without gone).trace e =
      (code.trace e).filter fun p => !gone.contains p.2.label := by
  induction code generalizing e with
  | skip => rfl
  | seq a b iha ihb =>
    simp only [Code.without, Code.trace, iha, ihb, List.filter_append, List.filter_map]
    rfl
  | loop par lo hi body ih =>
    simp only [Code.without, Code.trace, ih, List.filter_flatMap, List.filter_map]
    rfl
  | guard c body ih =>
    simp only [Code.without, Code.trace]
    split
    · exact ih e
    · rfl
  | assign s =>
    simp only [Code.without]
    split <;> rename_i h
    · simp only [Code.trace, Stmt.event, List.filter, h, Bool.not_true]
    · simp only [Code.trace, Stmt.event, List.filter, eq_false_of_ne_true h, Bool.not_false]

/-- Leaving out the instances in `gone` changes only the arrays in `but`, when these
    instances write only there, and what reads such a cell comes after another instance
    that wrote it, and that also ran after each of `gone` that wrote it before. -/
theorem runAll_without (I : Interp V) (but : List String) (gone : Event → Bool)
    (l : List (Time × Event)) (sorted : l.Pairwise fun p q => earlier p.1 q.1 = true)
    (written : ∀ p ∈ l, gone p.2 = true → p.2.write.array ∈ but)
    (seen : ∀ r ∈ l, gone r.2 = false → ∀ c ∈ r.2.value.reads, c.array ∈ but →
      ∃ w ∈ l, gone w.2 = false ∧ w.2.write = c ∧ earlier w.1 r.1 = true)
    (last : ∀ r ∈ l, gone r.2 = false → ∀ c ∈ r.2.value.reads, c.array ∈ but →
      ∀ g ∈ l, gone g.2 = true → g.2.write = c → earlier g.1 r.1 = true →
      ∃ w ∈ l, gone w.2 = false ∧ w.2.write = c ∧ earlier w.1 r.1 = true ∧
        earlier g.1 w.1 = true) (m : Mem V) :
    Mem.Same but (runAll I l m) (runAll I (l.filter fun p => !gone p.2) m) := by
  suffices h : ∀ (post pre : List (Time × Event)) (m₁ m₂ : Mem V), l = pre ++ post →
      (∀ c : Cell, c.array ∉ but ∨ ((∃ w ∈ pre, gone w.2 = false ∧ w.2.write = c) ∧
          ∀ g ∈ pre, gone g.2 = true → g.2.write = c →
            ∃ w ∈ pre, gone w.2 = false ∧ w.2.write = c ∧ earlier g.1 w.1 = true) →
        m₁ c = m₂ c) →
      Mem.Same but (runAll I post m₁) (runAll I (post.filter fun p => !gone p.2) m₂) from
    h l [] m m rfl fun _ _ => rfl
  intro post
  induction post with
  | nil => exact fun _ _ _ _ h c hc => h c (.inl hc)
  | cons r post ih =>
    intro pre m₁ m₂ hl h
    have hr : r ∈ l := by simp [hl]
    have before : ∀ w ∈ l, earlier w.1 r.1 = true → w ∈ pre := by
      intro w hw he
      rw [hl] at hw sorted
      rcases List.mem_append.mp hw with hw | hw
      · exact hw
      · rcases List.mem_cons.mp hw with rfl | hw
        · exact (earlier_asymm he he).elim
        · have := List.rel_of_pairwise_cons (List.pairwise_append.mp sorted).2.1 hw
          exact (earlier_asymm he this).elim
    have after : ∀ w ∈ pre, earlier w.1 r.1 = true := fun w hw => by
      rw [hl] at sorted
      exact (List.pairwise_append.mp sorted).2.2 w hw r List.mem_cons_self
    have hl' : l = (pre ++ [r]) ++ post := by simp [hl]
    by_cases hg : gone r.2 = true
    · rw [List.filter_cons_of_neg (by simp [hg])]
      refine ih (pre ++ [r]) (r.2.run I m₁) m₂ hl' fun c hc => ?_
      have old : ∀ w ∈ pre ++ [r], gone w.2 = false → w ∈ pre := by
        intro w hw h1
        rcases List.mem_append.mp hw with hw | hw
        · exact hw
        · simp only [List.mem_singleton] at hw
          subst hw; simp [hg] at h1
      have hc' : c.array ∉ but ∨ ((∃ w ∈ pre, gone w.2 = false ∧ w.2.write = c) ∧
          ∀ g ∈ pre, gone g.2 = true → g.2.write = c →
            ∃ w ∈ pre, gone w.2 = false ∧ w.2.write = c ∧ earlier g.1 w.1 = true) := by
        refine hc.imp_right fun ⟨⟨w, hw, h1, h2⟩, h3⟩ => ⟨⟨w, old w hw h1, h1, h2⟩, ?_⟩
        intro g hg' h4 h5
        obtain ⟨w, hw, h6, h7⟩ := h3 g (List.mem_append_left _ hg') h4 h5
        exact ⟨w, old w hw h6, h6, h7⟩
      have hne : c ≠ r.2.write := by
        rintro rfl
        rcases hc with hc | ⟨_, h3⟩
        · exact hc (written r hr hg)
        · obtain ⟨w, hw, h1, h2, h4⟩ := h3 r (by simp) hg rfl
          exact earlier_asymm h4 (after w (old w hw h1))
      simp only [Event.run, hne, if_false]
      exact h c hc'
    · have hg' : gone r.2 = false := by simpa using hg
      rw [List.filter_cons_of_pos (by simp [hg'])]
      refine ih (pre ++ [r]) (r.2.run I m₁) (r.2.run I m₂) hl' fun c hc => ?_
      have hv : r.2.value.eval I m₁ = r.2.value.eval I m₂ :=
        Expr.eval_congr I _ _ _ fun c hc => h c <| by
          by_cases hb : c.array ∈ but
          · obtain ⟨w, hw, h1, h2, h3⟩ := seen r hr hg' c hc hb
            refine .inr ⟨⟨w, before w hw h3, h1, h2⟩, fun g hgp h4 h5 => ?_⟩
            obtain ⟨w, hw, h1, h2, h3, h6⟩ :=
              last r hr hg' c hc hb g (by simp [hl, hgp]) h4 h5 (after g hgp)
            exact ⟨w, before w hw h3, h1, h2, h6⟩
          · exact .inl hb
      by_cases hw : c = r.2.write
      · simp [Event.run, hw, hv]
      · simp only [Event.run, hw, if_false]
        have old : ∀ w ∈ pre ++ [r], w.2.write = c → w ∈ pre := by
          intro w hw' h2
          rcases List.mem_append.mp hw' with hw' | hw'
          · exact hw'
          · simp only [List.mem_singleton] at hw'
            subst hw'; exact (hw h2.symm).elim
        refine h c (hc.imp_right fun ⟨⟨w, hw', h1, h2⟩, h3⟩ =>
          ⟨⟨w, old w hw' h2, h1, h2⟩, fun g hg' h4 h5 => ?_⟩)
        obtain ⟨w, hw', h6, h7, h8⟩ := h3 g (List.mem_append_left _ hg') h4 h5
        exact ⟨w, old w hw' h7, h6, h7, h8⟩

/-! ## A sum in the cell where it is stored -/

def Expr.arrays (v : Expr Access Ix) : List String := v.reads.map (·.array)

/-- The arrays a program writes. -/
def Code.writes : Code → List String
  | skip => []
  | seq a b => a.writes ++ b.writes
  | loop _ _ _ body | guard _ body => body.writes
  | assign s => [s.write.array]

/-- The program adds terms to the cell `a`, does not use it otherwise, and does not touch
    the array of `b`. -/
def Code.addsTo (a b : Access) : Code → Bool
  | skip => true
  | seq p q => p.addsTo a b && q.addsTo a b
  | loop _ _ _ body | guard _ body => body.addsTo a b
  | assign s =>
    if s.write = a then match s.value with
      | .bin op (.read r) term => op = "+" && r = a &&
          !term.arrays.contains a.array && !term.arrays.contains b.array
      | _ => false
    else s.write.array ≠ a.array && s.write.array ≠ b.array &&
      !s.value.arrays.contains a.array && !s.value.arrays.contains b.array

/-- The same terms, added to the cell `b`. -/
def Code.addedTo (a b : Access) : Code → Code
  | skip => .skip
  | seq p q => .seq (p.addedTo a b) (q.addedTo a b)
  | loop parallel lo hi body => .loop parallel lo hi (body.addedTo a b)
  | guard c body => .guard c (body.addedTo a b)
  | assign s =>
    if s.write = a then match s.value with
      | .bin op (.read _) term => .assign { s with write := b, value := .bin op (.read b) term }
      | _ => .assign s
    else .assign s

/-- What a finished sum in `a` is added to before it is stored: `none` where the sum is
    stored as it is, and no answer for another expression. -/
def addend (a : Access) : Expr Access Ix → Option (Option (Expr Access Ix))
  | .read r => if r = a then some none else none
  | .bin op u v =>
    if op = "+" ∧ v = .read a then some (some u)
    else if op = "+" ∧ u = .read a then some (some v) else none
  | _ => none

/-- How the sum starts in the cell where it is stored: `s` started it, and `t` stored it.
    `y := y + sum` needs no start. -/
def started (s t : Stmt) : Code :=
  match addend s.write t.value with
  | some (some u) =>
    if u = .read t.write then .skip else .assign { s with write := t.write, value := u }
  | _ => .assign { s with write := t.write }

/-- The parts of a sum in the scratch array `name`: the start, the steps and the store. -/
def sumIn (name : String) : Code → Code → Option (Stmt × Code × Stmt)
  | .assign s, .seq body (.assign t) =>
    if s.write.array = name then some (s, body, t) else none
  | _, _ => none

/-- The program with the sums of the scratch array `name` added up where they are stored. -/
def Code.inPlace (name : String) : Code → Code
  | seq a rest =>
    match sumIn name a rest with
    | some (s, body, t) => .seq (started s t) (.seq (body.addedTo s.write t.write) .skip)
    | none => .seq (a.inPlace name) (rest.inPlace name)
  | loop parallel lo hi body => .loop parallel lo hi (body.inPlace name)
  | guard c body => .guard c (body.inPlace name)
  | c => c

def Access.scoped (n : Nat) (a : Access) : Bool := a.index.all (·.scoped n)

/-- Each use of `name` is a sum that `inPlace` can move into `array`, `n` variables being
    known around the program. Where the sum is added to something as it is stored, moving
    it regroups it, and `exact` has to allow that. -/
def Code.movable (name array : String) (exact : Bool) : Code → Nat → Bool
  | seq a rest, n =>
    match sumIn name a rest with
    | some (s, body, t) =>
      s.write.scoped n && t.write.scoped n && t.write.array = array && name ≠ array &&
      s.value = .index (.const 0) && body.addsTo s.write t.write &&
      match addend s.write t.value with
      | some none => true
      | some (some u) => exact && !u.arrays.contains name &&
          u.arrays.all fun a => !body.writes.contains a
      | none => false
    | none => a.movable name array exact n && rest.movable name array exact n
  | loop _ _ _ body, n => body.movable name array exact (n + 1)
  | guard _ body, n => body.movable name array exact n
  | skip, _ => true
  | assign s, _ => s.write.array ≠ name && !s.value.arrays.contains name

/-- The two arrays keep the same of every value, and keep a value they hold as it is. -/
structure Alike (I : Interp V) (name array : String) : Prop where
  same : ∀ v, I.store name v = I.store array v
  twice : ∀ v, I.store array (I.store array v) = I.store array v

/-- What `movable` asks of the arithmetic. -/
def Moves (I : Interp V) (name array : String) (exact : Bool) : Prop :=
  if exact then Exact I name ∧ Exact I array else Alike I name array

theorem Access.eval_scoped {a : Access} {e v : Env} (h : a.scoped e.length = true) :
    a.eval (e ++ v) = a.eval e := by
  simp only [Access.scoped, List.all_eq_true] at h
  simp only [Access.eval, Cell.mk.injEq, true_and, List.map_inj_left]
  exact fun i hi => Ix.eval_scoped (h i hi)

theorem Stmt.reads_event {s : Stmt} {e : Env} {c : Cell}
    (h : c ∈ (s.event e).value.reads) : c.array ∈ s.value.arrays := by
  have reads : ∀ v : Expr Access Ix, (v.map (·.eval e) (·.eval e)).reads =
      v.reads.map (·.eval e) := by
    intro v; induction v <;> simp_all [Expr.map, Expr.reads]
  simp only [Stmt.event, reads, List.mem_map] at h
  obtain ⟨r, hr, rfl⟩ := h
  exact List.mem_map.mpr ⟨r, hr, rfl⟩

/-- A program leaves alone the arrays it does not write. -/
theorem Code.exec_keeps (I : Interp V) (code : Code) (e : Env) (m : Mem V) (c : Cell)
    (h : c.array ∉ code.writes) : code.exec I e m c = m c := by
  induction code generalizing e m with
  | skip => rfl
  | seq a b iha ihb =>
    simp only [Code.writes, List.mem_append, not_or] at h
    rw [Code.exec, ihb _ _ h.2, iha _ _ h.1]
  | loop _ lo hi body ih =>
    simp only [Code.exec]
    generalize span (lo.eval e) (hi.eval e) = l
    induction l generalizing m with
    | nil => rfl
    | cons i l ihl => rw [List.foldl_cons, ihl, ih _ _ h]
  | guard _ body ih =>
    simp only [Code.exec]
    split
    · exact ih _ _ h
    · rfl
  | assign s =>
    have : c ≠ s.write.eval e := fun hc => h (by simp [Code.writes, hc, Access.eval])
    simp [Code.exec, Event.run, Stmt.event, this]

/-- Adding the same terms to another cell: what holds of the two cells before, and after
    each step, holds at the end, and all else is the same. -/
theorem Code.addedTo_same (I : Interp V) {a b : Access} {e : Env}
    (ha : a.scoped e.length = true) (hb : b.scoped e.length = true)
    (P : V → V → Prop) (step : ∀ p q t, P p q →
      P (I.store a.array (I.bin "+" p t)) (I.store b.array (I.bin "+" q t)))
    (code : Code) (ok : code.addsTo a b = true) (v : Env) (m m' : Mem V)
    (h : (∀ c : Cell, c.array ≠ a.array → c ≠ b.eval e → m c = m' c) ∧
      P (m (a.eval e)) (m' (b.eval e))) :
    (∀ c : Cell, c.array ≠ a.array → c ≠ b.eval e →
      code.exec I (e ++ v) m c = (code.addedTo a b).exec I (e ++ v) m' c) ∧
      P (code.exec I (e ++ v) m (a.eval e))
        ((code.addedTo a b).exec I (e ++ v) m' (b.eval e)) := by
  induction code generalizing v m m' with
  | skip => exact h
  | seq p q ihp ihq =>
    simp only [Code.addsTo, Bool.and_eq_true] at ok
    exact ihq ok.2 v _ _ (ihp ok.1 v _ _ h)
  | loop _ lo hi body ih =>
    simp only [Code.exec, Code.addedTo]
    generalize span (lo.eval (e ++ v)) (hi.eval (e ++ v)) = l
    induction l generalizing m m' with
    | nil => exact h
    | cons i l ihl =>
      rw [List.foldl_cons, List.foldl_cons, List.append_assoc]
      exact ihl _ _ (ih ok (v ++ [i]) m m' h)
  | guard c body ih =>
    simp only [Code.exec, Code.addedTo]
    split
    · exact ih ok v m m' h
    · exact h
  | assign s =>
    have same : ∀ t : Stmt, a.array ∉ t.value.arrays → b.array ∉ t.value.arrays →
        (t.event (e ++ v)).value.eval I m = (t.event (e ++ v)).value.eval I m' :=
      fun t h1 h2 => Expr.eval_congr I _ _ _ fun c hc => h.1 c
        (fun h => h1 (h ▸ Stmt.reads_event hc))
        (fun h => h2 (by have := Stmt.reads_event hc; rwa [h] at this))
    simp only [Code.addsTo] at ok
    simp only [Code.addedTo]
    split at ok
    · rename_i hw
      simp only [hw, if_true]
      split at ok
      · rename_i op r term hv
        simp only [Bool.and_eq_true, decide_eq_true_eq, Bool.not_eq_true',
          List.contains_eq_mem, decide_eq_false_iff_not] at ok
        obtain ⟨⟨⟨rfl, rfl⟩, h1⟩, h2⟩ := ok
        have ht := same ⟨s.label, s.point, term, s.write⟩ h1 h2
        simp only [Stmt.event] at ht
        simp only [hv, Code.exec, Event.run, Stmt.event, Expr.map, Expr.eval, hw,
          Access.eval_scoped ha, Access.eval_scoped hb, if_true, ht]
        refine ⟨fun c h1 h2 => ?_, step _ _ _ h.2⟩
        have : c ≠ r.eval e := fun hc => h1 (by rw [hc]; rfl)
        simp only [this, h2, if_false]
        exact h.1 c h1 h2
      · cases ok
    · rename_i hw
      simp only [Bool.and_eq_true, decide_eq_true_eq, Bool.not_eq_true', List.contains_eq_mem,
        decide_eq_false_iff_not, ne_eq] at ok
      obtain ⟨⟨⟨h1, h2⟩, h3⟩, h4⟩ := ok
      have ne : ∀ {d : Cell}, d.array ≠ s.write.array → d ≠ s.write.eval (e ++ v) :=
        fun h hd => h (by rw [hd]; rfl)
      simp only [hw, if_false, Code.exec, Event.run, same s h3 h4]
      simp only [Stmt.event]
      rw [if_neg (ne (d := a.eval e) fun h => h1 h.symm),
        if_neg (ne (d := b.eval e) fun h => h2 h.symm)]
      refine ⟨fun c hc hc' => ?_, h.2⟩
      split
      · rfl
      · exact h.1 c hc hc'

theorem addend_plain {a : Access} {v : Expr Access Ix} (h : addend a v = some none) :
    v = .read a := by
  unfold addend at h
  split at h
  · split at h
    · rename_i h'; rw [h']
    · cases h
  · split at h
    · cases h
    · split at h <;> cases h
  · cases h

theorem addend_sum {a : Access} {v u : Expr Access Ix} (h : addend a v = some (some u)) :
    v = .bin "+" u (.read a) ∨ v = .bin "+" (.read a) u := by
  unfold addend at h
  split at h
  · split at h <;> cases h
  · split at h
    · rename_i h'
      simp only [Option.some.injEq] at h
      exact .inl (by rw [h'.1, h'.2, h])
    · split at h
      · rename_i h'
        simp only [Option.some.injEq] at h
        exact .inr (by rw [h'.1, h'.2, h])
      · cases h
  · cases h

theorem sumIn_some {name : String} {a rest : Code} {s t : Stmt} {body : Code}
    (h : sumIn name a rest = some (s, body, t)) :
    a = .assign s ∧ rest = .seq body (.assign t) ∧ s.write.array = name := by
  unfold sumIn at h
  split at h
  · split at h
    · rename_i hn
      simp only [Option.some.injEq, Prod.mk.injEq] at h
      obtain ⟨rfl, rfl, rfl⟩ := h
      exact ⟨rfl, rfl, hn⟩
    · cases h
  · cases h

/-- Adding a sum up where it is stored leaves the same memory, but for the scratch array. -/
theorem Code.inPlace_same (I : Interp V) {name array : String} {exact : Bool}
    (H : Moves I name array exact) (code : Code) (e : Env)
    (ok : code.movable name array exact e.length = true) (m m' : Mem V)
    (h : Mem.Same [name] m m') :
    Mem.Same [name] (code.exec I e m) ((code.inPlace name).exec I e m') := by
  simp only [Mem.Same, List.mem_singleton] at *
  induction code generalizing e m m' with
  | skip => exact h
  | loop _ lo hi body ih =>
    simp only [Code.exec, Code.inPlace]
    generalize span (lo.eval e) (hi.eval e) = l
    induction l generalizing m m' with
    | nil => exact h
    | cons i l ihl =>
      rw [List.foldl_cons, List.foldl_cons]
      exact ihl _ _ (ih (e ++ [i]) (by simpa [Code.movable] using ok) m m' h)
  | guard c body ih =>
    simp only [Code.exec, Code.inPlace]
    split
    · exact ih e ok m m' h
    · exact h
  | assign s =>
    simp only [Code.movable, Bool.and_eq_true, decide_eq_true_eq, ne_eq, Bool.not_eq_true',
      List.contains_eq_mem, decide_eq_false_iff_not] at ok
    have hv : (s.event e).value.eval I m = (s.event e).value.eval I m' :=
      Expr.eval_congr I _ _ _ fun c hc => h c fun h => ok.2 (h ▸ Stmt.reads_event hc)
    intro c hc
    simp only [Code.inPlace, Code.exec, Event.run, hv]
    split
    · rfl
    · exact h c hc
  | seq a rest iha ihr =>
    simp only [Code.movable] at ok
    simp only [Code.inPlace]
    split at ok
    · rename_i s body t hs
      obtain ⟨rfl, rfl, hname⟩ := sumIn_some hs
      simp only [Bool.and_eq_true, decide_eq_true_eq, ne_eq] at ok
      obtain ⟨⟨⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩, h7⟩ := ok
      have hafter : ∀ x : Mem V, (Code.assign t).exec I e x = fun c =>
          if c = t.write.eval e then
            I.store array ((t.value.map (·.eval e) (·.eval e)).eval I x) else x c := by
        intro x; funext c
        simp only [Code.exec, Event.run, Stmt.event, Access.eval, h3]
      have hstart : ∀ x : Mem V, (Code.assign s).exec I e x = fun c =>
          if c = s.write.eval e then I.store name (I.index 0) else x c := by
        intro x; funext c
        simp only [Code.exec, Event.run, Stmt.event, h5, Expr.map, Expr.eval, Ix.eval,
          Access.eval, hname]
      -- the state of the two sums, step after step
      have run := fun P step m₁ m₂ start => by
        have := Code.addedTo_same I h1 h2 P step body h6 [] m₁ m₂ start
        rwa [List.append_nil] at this
      have finish : ∀ m₁ : Mem V, (.seq (.assign s) (.seq body (.assign t)) : Code).exec I e m₁
          = (Code.assign t).exec I e (body.exec I e ((Code.assign s).exec I e m₁)) :=
        fun _ => rfl
      rw [finish]
      show ∀ c : Cell, c.array ≠ name → _ =
        (body.addedTo s.write t.write).exec I e ((started s t).exec I e m') c
      split at h7
      · rename_i hadd
        have hval := addend_plain hadd
        have alike : Alike I name array := by
          unfold Moves at H
          split at H
          · exact ⟨fun v => by rw [H.1.stored, H.2.stored], fun v => by
              rw [H.2.stored, H.2.stored]⟩
          · exact H
        have hbegin : (started s t).exec I e m' = fun c =>
            if c = t.write.eval e then I.store array (I.index 0) else m' c := by
          funext c
          simp only [started, hadd, Code.exec, Event.run, Stmt.event, h5, Expr.map, Expr.eval,
            Ix.eval, Access.eval, h3]
        rw [hafter, hstart, hbegin]
        obtain ⟨r1, r2⟩ := run (fun p q => p = q ∧ I.store array q = q) (by
          rintro p q v ⟨rfl, _⟩
          rw [hname, h3, alike.same]
          exact ⟨rfl, alike.twice _⟩) (fun c =>
            if c = s.write.eval e then I.store name (I.index 0) else m c) (fun c =>
            if c = t.write.eval e then I.store array (I.index 0) else m' c)
          ⟨fun c h1 h2 => by
            have : c ≠ s.write.eval e := fun hc => h1 (by rw [hc]; rfl)
            simp only [this, h2, if_false]
            exact h c (hname ▸ h1), by
            simp only [if_true, alike.same]
            exact ⟨trivial, alike.twice _⟩⟩
        intro c hc
        by_cases hw : c = t.write.eval e
        · simp only [hw, if_true, hval, Expr.map, Expr.eval]
          rw [r2.1, r2.2]
        · simp only [hw, if_false]
          exact r1 c (hname ▸ hc) hw
      · rename_i u hadd
        simp only [Bool.and_eq_true, Bool.not_eq_true', List.contains_eq_mem,
          decide_eq_false_iff_not, List.all_eq_true] at h7
        obtain ⟨⟨hex, hu1⟩, hu2⟩ := h7
        rw [hex] at H
        simp only [Moves, if_true] at H
        -- what the sum is added to, which is the same before and after it
        have hu : ∀ x : Mem V, (∀ c : Cell, c.array ∈ u.arrays → x c = m' c) →
            (u.map (·.eval e) (·.eval e)).eval I x
              = (u.map (·.eval e) (·.eval e)).eval I m' := fun x hx =>
          Expr.eval_congr I _ _ _ fun c hc => hx c
            (Stmt.reads_event (s := ⟨0, [], u, t.write⟩) hc)
        have hbegin : (started s t).exec I e m' = fun c =>
            if c = t.write.eval e then (u.map (·.eval e) (·.eval e)).eval I m' else m' c := by
          funext c
          simp only [started, hadd]
          split
          · rename_i hr
            simp only [Code.exec, hr, Expr.map, Expr.eval]
            split
            · rename_i hc; rw [hc]
            · rfl
          · simp only [Code.exec, Event.run, Stmt.event, Access.eval, h3, H.2.stored]
        rw [hafter, hstart, hbegin]
        obtain ⟨r1, r2⟩ := run (fun p q =>
            q = I.bin "+" ((u.map (·.eval e) (·.eval e)).eval I m') p) (by
          rintro p q v rfl
          rw [hname, h3, H.1.stored, H.2.stored, H.2.assoc]) (fun c =>
            if c = s.write.eval e then I.store name (I.index 0) else m c) (fun c =>
            if c = t.write.eval e then (u.map (·.eval e) (·.eval e)).eval I m' else m' c)
          ⟨fun c h1 h2 => by
            have : c ≠ s.write.eval e := fun hc => h1 (by rw [hc]; rfl)
            simp only [this, h2, if_false]
            exact h c (hname ▸ h1), by
            simp only [if_true, H.1.stored, H.2.zero]⟩
        intro c hc
        by_cases hw : c = t.write.eval e
        · have hkeep := hu (body.exec I e fun c =>
              if c = s.write.eval e then I.store name (I.index 0) else m c) (fun c hc => by
            rw [Code.exec_keeps I body e _ c (by simpa using hu2 _ hc)]
            have : c ≠ s.write.eval e := fun h => hu1 (by
              rw [h] at hc; rw [← hname]; exact hc)
            simp only [this, if_false]
            exact h c fun h => hu1 (h ▸ hc))
          rw [hw, r2]
          simp only [if_true, H.2.stored]
          rcases addend_sum hadd with hval | hval
          · simp only [hval, Expr.map, Expr.eval, hkeep]
          · simp only [hval, Expr.map, Expr.eval, hkeep]
            exact H.2.comm _ _
        · simp only [hw, if_false]
          exact r1 c (hname ▸ hc) hw
      · cases h7
    · rename_i hs
      simp only [Bool.and_eq_true] at ok
      exact ihr e ok.2 _ _ (iha e ok.1 _ _ h)

end Loopty
