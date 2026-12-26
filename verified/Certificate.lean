import Sums

/-!
A reordering that is legal at every size.

`Reorder.lean` runs both programs at one size. Here a certificate says which old
instance each new one runs, and by which loops the order of each conflicting pair
is kept. `Certificate.obligations` turns it into linear statements about integers
with the sizes left open, and `Certificate.sound` proves that they are enough.

Before that, the old program may be changed in the ways of `Sums.lean`: statements
whose values nobody reads are left out, and sums are added up where they are stored.
What is reordered is the program after that, `Certificate.middle`.

Whoever wrote the certificate is not trusted: a wrong one leaves a false statement.
-/

namespace Loopty

/-! ## Expressions in other variables -/

/-- What each integer variable stands for, in terms of others. -/
abbrev Place := Nat → Ix

/-- At `e`, the place gives the variables the values `f`. -/
def Place.Gives (p : Place) (e f : Env) : Prop := ∀ k, (p k).eval e = f.getD k 0

def Ix.at (p : Place) : Ix → Ix
  | var k => p k
  | const c => .const c
  | add a b => .add (a.at p) (b.at p)
  | mul c a => .mul c (a.at p)
  | div a d => .div (a.at p) d
  | mod a d => .mod (a.at p) d
  | min a b => .min (a.at p) (b.at p)
  | max a b => .max (a.at p) (b.at p)

theorem Ix.eval_at {e f : Env} {p : Place} (h : p.Gives e f) (a : Ix) :
    (a.at p).eval e = a.eval f := by
  induction a with
  | var k => exact h k
  | const => rfl
  | add _ _ iha ihb | min _ _ iha ihb | max _ _ iha ihb => simp only [Ix.at, Ix.eval, iha, ihb]
  | mul _ _ ih | div _ _ ih | mod _ _ ih => simp only [Ix.at, Ix.eval, ih]

def Cond.at (p : Place) : Cond → Cond
  | le a b => .le (a.at p) (b.at p)
  | eq a b => .eq (a.at p) (b.at p)
  | and a b => .and (a.at p) (b.at p)
  | or a b => .or (a.at p) (b.at p)
  | not a => .not (a.at p)

theorem Cond.eval_at {e f : Env} {p : Place} (h : p.Gives e f) (c : Cond) :
    (c.at p).eval e = c.eval f := by
  induction c with
  | le | eq => simp only [Cond.at, Cond.eval, Ix.eval_at h]
  | and _ _ iha ihb | or _ _ iha ihb => simp only [Cond.at, Cond.eval, iha, ihb]
  | not _ ih => simp only [Cond.at, Cond.eval, ih]

def Access.at (p : Place) (a : Access) : Access := ⟨a.array, a.index.map (·.at p)⟩

def Stmt.at (p : Place) (s : Stmt) : Stmt :=
  ⟨s.label, s.point.map (·.at p), s.value.map (·.at p) (·.at p), s.write.at p⟩

theorem Expr.map_map {R I R' I' R'' I'' : Type} (f : R → R') (g : I → I') (f' : R' → R'')
    (g' : I' → I'') (v : Expr R I) :
    (v.map f g).map f' g' = v.map (fun r => f' (f r)) (fun i => g' (g i)) := by
  induction v <;> simp_all [Expr.map]

theorem Access.eval_at {e f : Env} {p : Place} (h : p.Gives e f) (a : Access) :
    (a.at p).eval e = a.eval f := by
  simp [Access.at, Access.eval, Ix.eval_at h, Function.comp_def]

theorem Stmt.event_at {e f : Env} {p : Place} (h : p.Gives e f) (s : Stmt) :
    (s.at p).event e = s.event f := by
  simp [Stmt.at, Stmt.event, Access.eval_at h, Ix.eval_at h, Expr.map_map, Function.comp_def]

theorem below {k n : Nat} (h : k < n) (a b : Ix) : (bif Nat.blt k n then a else b) = a := by
  rw [Nat.blt_eq.mpr h, cond_true]

theorem beyond {k n : Nat} (h : ¬ k < n) (a b : Ix) :
    (bif Nat.blt k n then a else b) = b := by
  rw [Bool.eq_false_iff.mpr fun x => h (Nat.blt_eq.mp x), cond_false]

/-- The first `n` variables, and no other. -/
def first (n : Nat) : Place := fun k => bif Nat.blt k n then .var k else .const 0

theorem first_gives {e v : Env} {n : Nat} (h : e.length = n) : (first n).Gives (e ++ v) e := by
  intro k
  subst h
  by_cases h : k < e.length
  · rw [first, below h]
    simp [Ix.eval, List.getD_eq_getElem?_getD, List.getElem?_append_left h]
  · simp [first, beyond h, h, Ix.eval, List.getD_eq_getElem?_getD]

/-- The first `n` variables, and those after the next `d`. -/
def second (n d : Nat) : Place := fun k => bif Nat.blt k n then .var k else .var (k + d)

theorem second_gives {e v w : Env} {n d : Nat} (h : e.length = n) (h' : v.length = d) :
    (second n d).Gives (e ++ (v ++ w)) (e ++ w) := by
  intro k
  subst h h'
  by_cases h : k < e.length
  · rw [second, below h]
    simp [Ix.eval, List.getD_eq_getElem?_getD, List.getElem?_append_left h]
  · have h1 : e.length ≤ k := Nat.le_of_not_lt h
    simp only [second, beyond h, Ix.eval, List.getD_eq_getElem?_getD]
    rw [List.getElem?_append_right (by omega), List.getElem?_append_right (by omega),
      List.getElem?_append_right (by omega)]
    congr 2; omega

/-- `count` variables, the first of them `first`. -/
def vars (first count : Nat) : List Ix := (List.range count).map fun k => .var (first + k)

theorem vars_eval (a b c : Env) : (vars a.length b.length).map (·.eval (a ++ (b ++ c))) = b := by
  refine List.ext_getElem? fun k => ?_
  simp only [vars, List.getElem?_map, List.map_map]
  by_cases h : k < b.length
  · simp [h, Function.comp_def, Ix.eval, List.getD_eq_getElem?_getD, List.getElem?_append,
      Nat.not_lt_of_le (Nat.le_add_right _ _)]
  · simp [Nat.le_of_not_lt h]

/-! ## Conditions, as propositions -/

/-- `Cond.eval` as a proposition, which `omega` can read. -/
def Cond.Holds (e : Env) : Cond → Prop
  | le a b => a.eval e ≤ b.eval e
  | eq a b => a.eval e = b.eval e
  | and p q => p.Holds e ∧ q.Holds e
  | or p q => p.Holds e ∨ q.Holds e
  | not p => ¬ p.Holds e

theorem Cond.holds_iff (e : Env) (c : Cond) : c.Holds e ↔ c.eval e = true := by
  induction c <;> simp_all [Cond.Holds, Cond.eval]

def Cond.yes : Cond := .le (.const 0) (.const 0)
def Cond.no : Cond := .le (.const 1) (.const 0)

theorem Cond.not_no {e : Env} : ¬ Cond.no.Holds e := by
  simp [Cond.no, Cond.Holds, Ix.eval]

/-- Two lists of expressions are equal, one by one. -/
def equal (p q : List Ix) : List Cond := List.zipWith .eq p q

theorem equal_holds {e : Env} {p q : List Ix} (len : p.length = q.length) :
    (∀ c ∈ equal p q, c.Holds e) ↔ p.map (·.eval e) = q.map (·.eval e) := by
  induction p generalizing q with
  | nil => cases q <;> simp_all [equal]
  | cons a p ih =>
    cases q with
    | nil => simp at len
    | cons b q =>
      have := ih (q := q) (by simpa using len)
      simp only [equal, List.zipWith_cons_cons, List.mem_cons, forall_eq_or_imp,
        List.map_cons, List.cons.injEq] at this ⊢
      rw [this]; rfl

def all : List Cond → Cond
  | [] => .yes
  | [c] => c
  | c :: cs => .and c (all cs)

theorem all_holds {e : Env} {cs : List Cond} : (all cs).Holds e ↔ ∀ c ∈ cs, c.Holds e := by
  fun_induction all cs <;> simp_all [Cond.Holds, Cond.yes]

def any : List Cond → Cond
  | [] => .no
  | [c] => c
  | c :: cs => .or c (any cs)

theorem any_holds {e : Env} {cs : List Cond} : (any cs).Holds e ↔ ∃ c ∈ cs, c.Holds e := by
  fun_induction any cs <;> simp_all [Cond.Holds, Cond.no, Ix.eval]

/-! ## The places where a program assigns -/

/-- One step of the time of a statement, as an expression. -/
inductive Mark where
  | seq (x : Ix)
  | par (x : Ix)
  deriving Repr

def Mark.eval (e : Env) : Mark → Step
  | seq x => .seq (x.eval e)
  | par x => .par (x.eval e)

def Mark.at (p : Place) : Mark → Mark
  | seq x => .seq (x.at p)
  | par x => .par (x.at p)

/-- An assignment with everything around it: how many loops, the conditions under
    which it runs, and its time. The loops are the variables after the sizes. -/
structure Site where
  depth : Nat
  conds : List Cond
  time : List Mark
  stmt : Stmt
  deriving Repr

def Site.time_at (s : Site) (e : Env) : Time := s.time.map (·.eval e)

/-- One instance of it, at the sizes and loops `e`. -/
def Site.run (s : Site) (e : Env) : Time × Event := (s.time_at e, s.stmt.event e)

/-- Every assignment of a program, `n` variables being known around it. -/
def Code.sites : Code → Nat → List Site
  | skip, _ => []
  | seq a b, n =>
      (a.sites n).map (fun s => { s with time := .seq (.const 0) :: s.time }) ++
      (b.sites n).map (fun s => { s with time := .seq (.const 1) :: s.time })
  | loop parallel lo hi body, n =>
      (body.sites (n + 1)).map fun s =>
        ⟨s.depth + 1,
          .le lo (.var n) :: .le (.add (.var n) (.const 1)) hi :: s.conds,
          (if parallel then .par (.var n) else .seq (.var n)) :: s.time, s.stmt⟩
  | guard c body, n => (body.sites n).map fun s => { s with conds := c :: s.conds }
  | assign s, _ => [⟨0, [], [], s⟩]

/-- The instances of a program are those of its assignments, wherever their
    conditions hold. -/
theorem Code.mem_trace {code : Code} {e : Env} (h : code.scoped e.length = true)
    {p : Time × Event} : p ∈ code.trace e ↔ ∃ s ∈ code.sites e.length, ∃ v : Env,
      v.length = s.depth ∧ (∀ c ∈ s.conds, c.eval (e ++ v) = true) ∧ p = s.run (e ++ v) := by
  induction code generalizing e p with
  | skip => simp [Code.trace, Code.sites]
  | seq a b iha ihb =>
    simp only [Code.scoped, Bool.and_eq_true] at h
    simp only [Code.trace, Code.sites, List.mem_append, List.mem_map]
    constructor
    · rintro (⟨q, hq, rfl⟩ | ⟨q, hq, rfl⟩)
      · obtain ⟨s, hs, v, hv, hc, rfl⟩ := (iha h.1).mp hq
        exact ⟨_, .inl ⟨s, hs, rfl⟩, v, hv, hc, rfl⟩
      · obtain ⟨s, hs, v, hv, hc, rfl⟩ := (ihb h.2).mp hq
        exact ⟨_, .inr ⟨s, hs, rfl⟩, v, hv, hc, rfl⟩
    · rintro ⟨_, (⟨s, hs, rfl⟩ | ⟨s, hs, rfl⟩), v, hv, hc, rfl⟩
      · exact .inl ⟨s.run (e ++ v), (iha h.1).mpr ⟨s, hs, v, hv, hc, rfl⟩, rfl⟩
      · exact .inr ⟨s.run (e ++ v), (ihb h.2).mpr ⟨s, hs, v, hv, hc, rfl⟩, rfl⟩
  | loop par lo hi body ih =>
    simp only [Code.scoped, Bool.and_eq_true] at h
    obtain ⟨⟨hlo, hhi⟩, hb⟩ := h
    have ih' : ∀ i : Int, ∀ {p : Time × Event}, _ := fun i p => ih (e := e ++ [i]) (p := p)
      (by simpa using hb)
    simp only [List.length_append, List.length_cons, List.length_nil, Nat.zero_add] at ih'
    have hvar : ∀ (i : Int) (v : Env), (Ix.var e.length).eval (e ++ i :: v) = i := by
      intro i v; simp [Ix.eval, List.getD_eq_getElem?_getD]
    have assoc : ∀ (i : Int) (v : Env), e ++ [i] ++ v = e ++ i :: v := by simp
    simp only [Code.trace, Code.sites, List.mem_flatMap, List.mem_map, mem_span]
    constructor
    · rintro ⟨i, hi, q, hq, rfl⟩
      obtain ⟨s, hs, v, hv, hc, rfl⟩ := (ih' i).mp hq
      refine ⟨_, ⟨s, hs, rfl⟩, i :: v, by simp [hv], ?_, ?_⟩
      · intro c hc'
        simp only [List.mem_cons] at hc'
        rcases hc' with rfl | rfl | hc'
        · simp only [Cond.eval, hvar, Ix.eval_scoped hlo, decide_eq_true_eq]; exact hi.1
        · simp only [Cond.eval, Ix.eval, Ix.eval_scoped hhi, decide_eq_true_eq]
          have := hvar i v
          simp only [Ix.eval] at this
          rw [this]; omega
        · rw [← assoc]; exact hc c hc'
      · cases par <;> simp [Site.run, Site.time_at, Mark.eval, hvar]
    · rintro ⟨_, ⟨s, hs, rfl⟩, v, hv, hc, rfl⟩
      cases v with
      | nil => simp at hv
      | cons i v =>
        have h1 := hc _ (List.mem_cons_self)
        have h2 := hc _ (List.mem_cons_of_mem _ List.mem_cons_self)
        simp only [Cond.eval, hvar, Ix.eval_scoped hlo, decide_eq_true_eq] at h1
        simp only [Cond.eval, Ix.eval, Ix.eval_scoped hhi, decide_eq_true_eq] at h2
        have h3 := hvar i v
        simp only [Ix.eval] at h3
        rw [h3] at h2
        refine ⟨i, ⟨h1, by omega⟩, s.run (e ++ [i] ++ v), (ih' i).mpr
          ⟨s, hs, v, by simpa using hv, fun c hc' => ?_, rfl⟩, ?_⟩
        · rw [assoc]; exact hc c (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ hc'))
        · cases par <;> simp [Site.run, Site.time_at, Mark.eval, hvar]
  | guard c body ih =>
    simp only [Code.scoped, Bool.and_eq_true] at h
    simp only [Code.trace, Code.sites, List.mem_map]
    constructor
    · intro hp
      split at hp
      · rename_i hg
        obtain ⟨s, hs, v, hv, hc, rfl⟩ := (ih h.2).mp hp
        refine ⟨_, ⟨s, hs, rfl⟩, v, hv, fun c' hc' => ?_, rfl⟩
        rcases List.mem_cons.mp hc' with rfl | hc'
        · rw [Cond.eval_scoped h.1]; exact hg
        · exact hc c' hc'
      · simp at hp
    · rintro ⟨_, ⟨s, hs, rfl⟩, v, hv, hc, rfl⟩
      have hg := hc c List.mem_cons_self
      rw [Cond.eval_scoped h.1] at hg
      simp only [hg, if_true]
      exact (ih h.2).mpr ⟨s, hs, v, hv, fun c' hc' => hc c' (List.mem_cons_of_mem _ hc'), rfl⟩
  | assign s =>
    simp only [Code.trace, Code.sites, List.mem_singleton]
    constructor
    · rintro rfl
      exact ⟨_, rfl, [], rfl, by simp, by simp [Site.run, Site.time_at]⟩
    · rintro ⟨_, rfl, v, hv, _, rfl⟩
      simp only [List.length_eq_zero_iff] at hv
      simp [hv, Site.run, Site.time_at]

/-! ## Order, one level at a time -/

/-- The cases in which one time is earlier than another: equal at the levels before
    one, and smaller there. A comparison of two constants is made at once. -/
def cases : List Mark → List Mark → List (List Cond)
  | a :: s, b :: t =>
      let x := match a with | .seq x | .par x => x
      let y := match b with | .seq y | .par y => y
      match x, y with
      | .const c, .const d =>
          if c < d then [[]] else if c = d then cases s t else []
      | x, y => [.le (.add x (.const 1)) y] :: (cases s t).map (.eq x y :: ·)
  | _, _ => []

theorem cases_holds {e : Env} {s t : List Mark}
    (h : earlier (s.map (·.eval e)) (t.map (·.eval e)) = true) :
    ∃ cs ∈ cases s t, ∀ c ∈ cs, c.Holds e := by
  induction s generalizing t with
  | nil => simp [earlier] at h
  | cons a s ih =>
    cases t with
    | nil => simp [earlier] at h
    | cons b t =>
      rw [List.map_cons, List.map_cons, earlier_cons] at h
      have value : ∀ m : Mark, (m.eval e).value =
          (match m with | .seq x | .par x => x).eval e := by
        intro m; cases m <;> rfl
      rw [value a, value b] at h
      simp only [cases]
      split
      · rename_i c d hc hd
        rw [hc, hd] at h
        simp only [Ix.eval] at h
        rcases h with h | ⟨h, h'⟩
        · exact ⟨[], by simp [h], by simp⟩
        · simp only [h, Int.lt_irrefl, if_false, if_true]; exact ih h'
      · rcases h with h | ⟨h, h'⟩
        · refine ⟨_, List.mem_cons_self, ?_⟩
          simp only [List.mem_singleton, forall_eq, Cond.Holds, Ix.eval]
          omega
        · obtain ⟨cs, hcs, hc⟩ := ih h'
          refine ⟨_, List.mem_cons_of_mem _ (List.mem_map_of_mem hcs), ?_⟩
          simp only [List.mem_cons, forall_eq_or_imp]
          exact ⟨h, hc⟩

theorem cases_earlier {e : Env} {s t : List Mark}
    (h : ∃ cs ∈ cases s t, ∀ c ∈ cs, c.Holds e) :
    earlier (s.map (·.eval e)) (t.map (·.eval e)) = true := by
  induction s generalizing t with
  | nil => simp [cases] at h
  | cons a s ih =>
    cases t with
    | nil => simp [cases] at h
    | cons b t =>
      rw [List.map_cons, List.map_cons, earlier_cons]
      have value : ∀ m : Mark, (m.eval e).value =
          (match m with | .seq x | .par x => x).eval e := by
        intro m; cases m <;> rfl
      rw [value a, value b]
      obtain ⟨cs, hcs, hc⟩ := h
      simp only [cases] at hcs
      split at hcs
      · rename_i c d hc hd
        rw [hc, hd]
        simp only [Ix.eval]
        split at hcs
        · exact .inl (by assumption)
        · split at hcs
          · exact .inr ⟨by assumption, ih ⟨cs, hcs, by assumption⟩⟩
          · simp at hcs
      · rcases List.mem_cons.mp hcs with rfl | hcs
        · simp only [List.mem_singleton, forall_eq, Cond.Holds, Ix.eval] at hc
          exact .inl (by omega)
        · obtain ⟨cs, hcs', rfl⟩ := List.mem_map.mp hcs
          simp only [List.mem_cons, forall_eq_or_imp] at hc
          exact .inr ⟨hc.1, ih ⟨cs, hcs', hc.2⟩⟩

/-- That one time is before another, decided at one of the `levels`. At every other
    level the two are equal. -/
def kept (levels : List Nat) (level : Nat) : List Mark → List Mark → Cond
  | .seq (.const c) :: s, .seq (.const d) :: t =>
      if c < d then .yes
      else if c = d then kept levels (level + 1) s t else .no
  | .seq x :: s, .seq y :: t =>
      let rest := .and (.eq x y) (kept levels (level + 1) s t)
      if levels.contains level then .or (.le (.add x (.const 1)) y) rest else rest
  | .par x :: s, .par y :: t => .and (.eq x y) (kept levels (level + 1) s t)
  | _, _ => .no

theorem before_seq {a b : Int} {s t : Time} :
    before (.seq a :: s) (.seq b :: t) = true ↔ a < b ∨ a = b ∧ before s t = true := by
  simp [before]

theorem before_par {a b : Int} {s t : Time} :
    before (.par a :: s) (.par b :: t) = true ↔ a = b ∧ before s t = true := by
  simp [before]

theorem kept_before {e : Env} {levels : List Nat} {level : Nat} {s t : List Mark}
    (h : (kept levels level s t).Holds e) :
    before (s.map (Mark.eval e)) (t.map (Mark.eval e)) = true := by
  induction s generalizing t level with
  | nil => simp [kept, Cond.not_no] at h
  | cons a s ih =>
    cases t with
    | nil => cases a <;> simp [kept, Cond.not_no] at h
    | cons b t =>
      simp only [List.map_cons]
      unfold kept at h
      split at h
      · rename_i heq heq'
        cases heq; cases heq'
        rw [Mark.eval, Mark.eval, before_seq]
        split at h
        · exact .inl (by assumption)
        · split at h
          · exact .inr ⟨by assumption, ih h⟩
          · exact (Cond.not_no h).elim
      · rename_i heq heq'
        cases heq; cases heq'
        rw [Mark.eval, Mark.eval, before_seq]
        dsimp only at h
        split at h
        · rcases h with h | ⟨h, h'⟩
          · exact .inl (Int.lt_of_add_one_le h)
          · exact .inr ⟨h, ih h'⟩
        · exact .inr ⟨h.1, ih h.2⟩
      · rename_i heq heq'
        cases heq; cases heq'
        rw [Mark.eval, Mark.eval, before_par]
        exact ⟨h.1, ih h.2⟩
      · exact (Cond.not_no h).elim

/-! ## The certificate -/

deriving instance Inhabited for Ix
instance : Inhabited Access := ⟨⟨"", []⟩⟩
instance : Inhabited Stmt := ⟨⟨0, [], .lit "", default⟩⟩
deriving instance Inhabited for Site

/-- The old assignment that a new one runs, and the values of the old loops there,
    in the sizes and the new loops. -/
structure Origin where
  site : Nat
  loops : List Ix
  deriving Repr, Inhabited

/-- Where the instances of an old assignment run now: `when` holds, at the new
    assignment `site`, with new loops given in the sizes and the old loops. -/
structure Image where
  when : Cond
  site : Nat
  loops : List Ix
  deriving Repr

/-- Why the order of two instances of new assignments is kept where both touch a cell
    of `array`: one of the `levels` of their times decides it. Without levels the
    claim is that no such pair has to keep its order. -/
structure Reason where
  first : Nat
  second : Nat
  array : String
  levels : List Nat
  deriving Repr

/-- Where a read sees the value it reads: `site` is an old assignment that reads, `read`
    one of its reads, and each image is an assignment that wrote the cell before. -/
structure Seen where
  site : Nat
  read : Nat
  images : List Image
  deriving Repr

/-- A scratch array whose sums are added up in `array`, where they are stored. With
    `exact` they are regrouped. -/
structure Move where
  name : String
  array : String
  exact : Bool
  deriving Repr

/-- What is said of two programs. Assignments are numbered as they are written. -/
structure Certificate where
  /-- How many of the integer variables are sizes. -/
  sizes : Nat
  /-- What is assumed of them. -/
  given : Cond
  /-- One for each new assignment. -/
  origins : List Origin
  /-- One list for each old assignment, a case for each piece of the map. -/
  images : List (List Image)
  reasons : List Reason
  /-- The labels of old assignments that no longer run, and the arrays they store in. -/
  gone : List Nat := []
  fills : List String := []
  seen : List Seen := []
  /-- The sums that are added up where they are stored. -/
  moves : List Move := []
  /-- The arrays whose sums are added up in another order. -/
  sums : List String := []
  /-- The arrays whose sum updates are atomic and may run in parallel. -/
  atomic : List String := []
  deriving Repr

/-- One of the things an obligation says: `goal` wherever `given` holds. -/
structure Claim where
  about : String
  given : List Cond
  goal : Cond
  deriving Repr

/-- Linear statements about `vars` integers: every claim, wherever `given` holds. -/
structure Obligation where
  vars : Nat
  given : List Cond
  claims : List Claim
  deriving Repr

def Obligation.Holds (o : Obligation) : Prop :=
  ∀ e : Env, e.length = o.vars → (∀ c ∈ o.given, c.Holds e) →
    ∀ x ∈ o.claims, (∀ c ∈ x.given, c.Holds e) → x.goal.Holds e

/-- Something to be seen without arithmetic. -/
def plain (about : String) (b : Bool) : List Obligation := if b then [] else [⟨0, [], [⟨about, [], .no⟩]⟩]

theorem plain_holds {about : String} {b : Bool} (h : ∀ o ∈ plain about b, o.Holds) :
    b = true := by
  cases b with
  | true => rfl
  | false => exact (Cond.not_no (h _ (by simp [plain]; rfl) [] rfl (by simp)
      ⟨about, [], .no⟩ (by simp) (by simp))).elim

/-! ## The same statement in other variables -/

def Access.agree (a b : Access) : Option (List Cond) :=
  if a.array = b.array ∧ a.index.length = b.index.length then some (equal a.index b.index)
  else none

theorem Access.agree_eval {e : Env} {a b : Access} {cs : List Cond} (h : a.agree b = some cs)
    (hc : ∀ c ∈ cs, c.Holds e) : a.eval e = b.eval e := by
  simp only [Access.agree] at h
  split at h
  · rename_i hab
    cases h
    have := (equal_holds hab.2).mp hc
    simp only [Access.eval, hab.1, this]
  · cases h

/-- What makes two values equal: the same tree, and equal integers in it. -/
def Expr.agree : Expr Access Ix → Expr Access Ix → Option (List Cond)
  | .read a, .read b => a.agree b
  | .index i, .index j => some [.eq i j]
  | .lit s, .lit t => if s = t then some [] else none
  | .un o a, .un p b => if o = p then a.agree b else none
  | .bin o a b, .bin p c d =>
      if o = p then do return (← a.agree c) ++ (← b.agree d) else none
  | .tern o a b c, .tern p d f g =>
      if o = p then do return (← a.agree d) ++ (← b.agree f) ++ (← c.agree g) else none
  | _, _ => none

theorem Expr.agree_eval {e : Env} {a b : Expr Access Ix} {cs : List Cond}
    (h : a.agree b = some cs) (hc : ∀ c ∈ cs, c.Holds e) :
    a.map (·.eval e) (·.eval e) = b.map (·.eval e) (·.eval e) := by
  induction a generalizing b cs with
  | read r => cases b <;> simp only [Expr.agree, reduceCtorEq] at h
              simp only [Expr.map, Access.agree_eval h hc]
  | index i =>
    cases b <;> simp only [Expr.agree, reduceCtorEq, Option.some.injEq] at h
    subst h
    have := hc _ List.mem_cons_self
    simp only [Cond.Holds] at this
    simp only [Expr.map, this]
  | lit s => cases b <;> simp_all [Expr.agree, Expr.map]
  | un o a ih =>
    cases b <;> simp only [Expr.agree, reduceCtorEq] at h
    split at h
    · rename_i ho; simp only [Expr.map, ho, ih h hc]
    · cases h
  | bin o a b iha ihb =>
    cases b <;> simp only [Expr.agree, reduceCtorEq] at h
    split at h
    · rename_i ho
      simp only [bind, pure, Option.bind_eq_some_iff, Option.some.injEq] at h
      obtain ⟨_, h1, _, h2, rfl⟩ := h
      simp only [Expr.map, ho, iha h1 fun c h => hc c (by simp [h]),
        ihb h2 fun c h => hc c (by simp [h])]
    · cases h
  | tern o a b c iha ihb ihc =>
    cases b <;> simp only [Expr.agree, reduceCtorEq] at h
    split at h
    · rename_i ho
      simp only [bind, pure, Option.bind_eq_some_iff, Option.some.injEq] at h
      obtain ⟨_, h1, _, h2, _, h3, rfl⟩ := h
      simp only [Expr.map, ho, iha h1 fun c h => hc c (by simp [h]),
        ihb h2 fun c h => hc c (by simp [h]), ihc h3 fun c h => hc c (by simp [h])]
    · cases h

def Stmt.agree (a b : Stmt) : Option (List Cond) :=
  if a.label = b.label ∧ a.point.length = b.point.length then do
    return equal a.point b.point ++ (← a.value.agree b.value) ++ (← a.write.agree b.write)
  else none

theorem Stmt.agree_event {e : Env} {a b : Stmt} {cs : List Cond} (h : a.agree b = some cs)
    (hc : ∀ c ∈ cs, c.Holds e) : a.event e = b.event e := by
  simp only [Stmt.agree] at h
  split at h
  · rename_i hab
    simp only [bind, pure, Option.bind_eq_some_iff, Option.some.injEq] at h
    obtain ⟨_, h1, _, h2, rfl⟩ := h
    have hp := (equal_holds hab.2).mp fun c h => hc c (by simp [h])
    simp only [Stmt.event, hab.1, hp, Expr.agree_eval h1 fun c h => hc c (by simp [h]),
      Access.agree_eval h2 fun c h => hc c (by simp [h])]
  · cases h

/-- The pairs of accesses that may touch a common cell, at least one of them a write. -/
def Stmt.conflicts (s t : Stmt) : List (Access × Access) :=
  ((s.write, t.write) :: t.value.reads.map (s.write, ·) ++
    s.value.reads.map (·, t.write)).filter
    (fun p => p.1.array = p.2.array ∧ p.1.index.length = p.2.index.length) |>.eraseDups

theorem Expr.reads_map {R I R' I' : Type} (f : R → R') (g : I → I') (v : Expr R I) :
    (v.map f g).reads = v.reads.map f := by
  induction v <;> simp_all [Expr.map, Expr.reads]

theorem Stmt.conflicts_complete {s t : Stmt} {e f : Env}
    (h : Conflict (s.event e) (t.event f)) :
    ∃ p ∈ s.conflicts t, p.1.index.length = p.2.index.length ∧
      p.1.index.map (·.eval e) = p.2.index.map (·.eval f) := by
  have same : ∀ a b : Access, a.eval e = b.eval f → a.array = b.array ∧
      a.index.length = b.index.length ∧ a.index.map (·.eval e) = b.index.map (·.eval f) := by
    intro a b h
    simp only [Access.eval, Cell.mk.injEq] at h
    exact ⟨h.1, by simpa using congrArg List.length h.2, h.2⟩
  simp only [Conflict, Stmt.event, Expr.reads_map, List.mem_map] at h
  simp only [Stmt.conflicts, List.mem_eraseDups, List.mem_filter, decide_eq_true_eq]
  rcases h with h | ⟨r, hr, h⟩ | ⟨r, hr, h⟩
  · obtain ⟨h1, h2, h3⟩ := same _ _ h
    exact ⟨(s.write, t.write), ⟨by simp, h1, h2⟩, h2, h3⟩
  · obtain ⟨h1, h2, h3⟩ := same _ _ h.symm
    exact ⟨(s.write, r), ⟨by simp [hr], h1, h2⟩, h2, h3⟩
  · obtain ⟨h1, h2, h3⟩ := same _ _ h
    exact ⟨(r, t.write), ⟨by simp [hr], h1, h2⟩, h2, h3⟩

/-- The assignment adds a term to the cell it writes. -/
def Stmt.adds (s : Stmt) : Bool :=
  match s.value with
  | .bin op (.read r) term => op = "+" && r = s.write && !term.arrays.contains s.write.array
  | _ => false

theorem Stmt.adds_event {s : Stmt} (h : s.adds = true) (e : Env) :
    (s.event e).adds = true := by
  unfold Stmt.adds at h
  split at h
  · rename_i op r term hv
    simp only [Bool.and_eq_true, decide_eq_true_eq, Bool.not_eq_true', List.contains_eq_mem,
      decide_eq_false_iff_not] at h
    obtain ⟨⟨rfl, rfl⟩, ht⟩ := h
    simp only [Event.adds, Stmt.event, hv, Expr.map, decide_true, Bool.true_and,
      Bool.not_eq_true', List.contains_eq_mem, decide_eq_false_iff_not]
    exact fun hr => ht (Stmt.reads_event (s := ⟨0, [], term, s.write⟩) hr)
  · cases h

/-- The two add to one array whose sums are exact, so they need no order. -/
def Stmt.free (sums : List String) (s t : Stmt) : Bool :=
  sums.contains s.write.array && s.adds && t.adds && s.write.array = t.write.array

/-- The pairs of accesses for which the two have to keep their order. -/
def Stmt.needed (sums : List String) (s t : Stmt) : List (Access × Access) :=
  if s.free sums t then [] else s.conflicts t

theorem Stmt.adds_conflict {s t : Stmt} {e f : Env} (hs : s.adds = true) (ht : t.adds = true)
    (same : s.write.array = t.write.array) (h : Conflict (s.event e) (t.event f)) :
    (s.event e).write = (t.event f).write := by
  have only : ∀ (u : Stmt) (g : Env) (c : Cell), u.adds = true → c.array = u.write.array →
      c ∈ (u.event g).value.reads → c = (u.event g).write := by
    intro u g c hu hc hr
    unfold Stmt.adds at hu
    split at hu
    · rename_i op r term hv
      simp only [Bool.and_eq_true, decide_eq_true_eq, Bool.not_eq_true', List.contains_eq_mem,
        decide_eq_false_iff_not] at hu
      obtain ⟨⟨_, rfl⟩, hterm⟩ := hu
      simp only [Stmt.event, hv, Expr.map, Expr.reads, List.singleton_append,
        List.mem_cons] at hr
      rcases hr with hr | hr
      · exact hr
      · exact (hterm (hc ▸ Stmt.reads_event (s := ⟨0, [], term, u.write⟩) hr)).elim
    · cases hu
  rcases h with h | h | h
  · exact h
  · exact only t f _ ht same h
  · exact (only s e _ hs same.symm h).symm

theorem Stmt.needed_complete {sums : List String} {s t : Stmt} {e f : Env}
    (h : Needed sums (s.event e) (t.event f)) :
    ∃ p ∈ s.needed sums t, p.1.index.length = p.2.index.length ∧
      p.1.index.map (·.eval e) = p.2.index.map (·.eval f) := by
  unfold Stmt.needed
  split
  · rename_i hf
    simp only [Stmt.free, Bool.and_eq_true, decide_eq_true_eq, List.contains_eq_mem] at hf
    obtain ⟨⟨⟨h1, h2⟩, h3⟩, h4⟩ := hf
    exact (h.2 ⟨h1, Stmt.adds_event h2 e, Stmt.adds_event h3 f,
      Stmt.adds_conflict h2 h3 h4 h.1⟩).elim
  · exact Stmt.conflicts_complete h.1

/-! ## What a certificate leaves to prove -/

namespace Certificate

variable (c : Certificate)

def origin (i : Nat) : Origin := c.origins.getD i default

/-- The old assignment that the new assignment `i` runs. -/
def old (source : List Site) (i : Nat) : Site := source.getD (c.origin i).site default

/-- The sizes and the old loops, where the sizes and the new loops are at `p`. -/
def back (i : Nat) (p : Place) : Place := fun k =>
  bif Nat.blt k c.sizes then .var k
  else (((c.origin i).loops.getD (k - c.sizes) (.const 0)).at p)

def levels (i j : Nat) (array : String) : List Nat :=
  match c.reasons.find? fun r => r.first = i ∧ r.second = j ∧ r.array = array with
  | some r => r.levels
  | none => []

def told (n : Nat) (what : String) : String := what ++ " " ++ toString n

/-- What can be read off both programs. -/
def shapes (source target : Code) (old new : List Site) : List Obligation :=
  plain "a bound, a guard or an assumption uses a loop that is not around it"
    (source.scoped c.sizes && target.scoped c.sizes && c.given.scoped c.sizes) ++
  plain "the old statements do not have a label each" (old.map (·.stmt.label)).Nodup ++
  (List.range old.length).flatMap (fun k => plain
    (told k "the point of old statement is not its loops")
    ((old.getD k default).stmt.point = vars c.sizes (old.getD k default).depth)) ++
  (List.range new.length).flatMap (fun i => plain
    (told i "there is no origin for new statement")
    ((c.origin i).site < old.length ∧
      (c.origin i).loops.length = (c.old old i).depth))

/-- Each new instance is an old one: it reads, computes and writes the same. -/
def comesFrom (old : List Site) (t : Site) (i : Nat) : List Obligation :=
  let p := first (c.sizes + t.depth)
  let q := c.back i p
  match (t.stmt.at p).agree ((c.old old i).stmt.at q) with
  | none => plain (told i "another computation in new statement") false
  | some same => [⟨c.sizes + t.depth, c.given :: t.conds.map (·.at p),
      [⟨told i "the old instance of new statement", [],
        all ((c.old old i).conds.map (·.at q) ++ same)⟩]⟩]

/-- Each old instance still runs. -/
def stillRuns (old new : List Site) (k : Nat) : Obligation :=
  let s := old.getD k default
  let p := first (c.sizes + s.depth)
  ⟨c.sizes + s.depth, c.given :: s.conds.map (·.at p),
    [⟨told k "every instance runs of old statement", [], any <| (c.images.getD k []).map fun x =>
      let t := new.getD x.site default
      let q : Place := fun k => bif Nat.blt k c.sizes then .var k
        else (x.loops.getD (k - c.sizes) (.const 0)).at p
      if x.site < new.length ∧ (c.origin x.site).site = k ∧ x.loops.length = t.depth ∧
          (c.origin x.site).loops.length = s.depth then
        all (x.when.at p :: t.conds.map (·.at q) ++
          equal ((c.origin x.site).loops.map (·.at q)) (vars c.sizes s.depth))
      else .no⟩]⟩

/-- No old instance runs twice. -/
def runsOnce (new : List Site) (i j : Nat) : List Obligation :=
  if (c.origin i).site = (c.origin j).site then
    let s := new.getD i default
    let t := new.getD j default
    let p := first (c.sizes + s.depth)
    let q := second c.sizes s.depth
    [⟨c.sizes + s.depth + t.depth,
      c.given :: s.conds.map (·.at p) ++ t.conds.map (·.at q),
      [⟨told j (told i "one instance runs twice, in new statements"),
        equal ((c.origin i).loops.map (·.at p)) ((c.origin j).loops.map (·.at q)),
        if i = j then all (equal (vars c.sizes s.depth) (vars (c.sizes + s.depth) t.depth))
        else .no⟩]⟩]
  else []

/-- The arrays whose sum updates may run in any order (sequentially or atomically). -/
def allSums : List String := c.sums ++ c.atomic

/-- A pair that shares a cell keeps its order. Two that add to one cell of an array in
    `sums` may run in either order, one after the other; in `atomic`, also in parallel. -/
def inOrder (old new : List Site) (i j : Nat) : Obligation :=
  let s := new.getD i default
  let t := new.getD j default
  let p := first (c.sizes + s.depth)
  let q := second c.sizes s.depth
  let earlier := cases ((c.old old i).time.map (·.at (c.back i p)))
    ((c.old old j).time.map (·.at (c.back j q)))
  let now := s.time.map (·.at p)
  let after := t.time.map (·.at q)
  ⟨c.sizes + s.depth + t.depth, c.given :: s.conds.map (·.at p) ++ t.conds.map (·.at q),
    ((s.stmt.needed c.allSums t.stmt).flatMap fun (a, b) => earlier.map fun was =>
      ⟨told j (told i s!"the order at {a.array} of new statements"),
        equal (a.index.map (·.at p)) (b.index.map (·.at q)) ++ was,
        kept (c.levels i j a.array) 0 now after⟩) ++
    if s.stmt.free c.sums t.stmt ∧ s.stmt.write.index.length = t.stmt.write.index.length then
      let each := List.range (now.length + after.length)
      earlier.map fun was =>
        ⟨told j (told i s!"one after the other at {s.stmt.write.array}, new statements"),
          equal (s.stmt.write.index.map (·.at p)) (t.stmt.write.index.map (·.at q)) ++ was,
          .or (kept each 0 now after) (kept each 0 after now)⟩
    else []⟩

/-- What is left to prove of an order. -/
def reorders (source target : Code) : List Obligation :=
  let old := source.sites c.sizes
  let new := target.sites c.sizes
  let each := List.range new.length
  c.shapes source target old new ++
  each.flatMap (fun i => c.comesFrom old (new.getD i default) i) ++
  (List.range old.length).map (c.stillRuns old new) ++
  each.flatMap (fun j => (List.range (j + 1)).flatMap fun i => c.runsOnce new i j) ++
  each.flatMap (fun i => each.map fun j => c.inOrder old new i j)

/-- One of the images named for read `n` of old statement `k`, whose loops come after the
    sizes, wrote the cell before, and `more` holds of it. -/
def stored (old : List Site) (k n : Nat) (more : Site → Place → Cond) : Cond :=
  let s := old.getD k default
  let p := first (c.sizes + s.depth)
  let a := s.stmt.value.reads.getD n default
  any <| (c.seen.filter fun x => x.site = k ∧ x.read = n).flatMap fun x =>
    x.images.map fun x =>
      let t := old.getD x.site default
      let q : Place := fun k => bif Nat.blt k c.sizes then .var k
        else (x.loops.getD (k - c.sizes) (.const 0)).at p
      if x.site < old.length ∧ ¬ c.gone.contains t.stmt.label ∧ x.loops.length = t.depth ∧
          t.stmt.write.array = a.array ∧
          t.stmt.write.index.length = a.index.length then
        all (x.when.at p :: t.conds.map (·.at q) ++
          equal (t.stmt.write.index.map (·.at q)) (a.index.map (·.at p)) ++
          [any ((cases (t.time.map (·.at q)) (s.time.map (·.at p))).map all), more t q])
      else .no

/-- Statements are left out: they store in scratch arrays only, and what reads such a cell
    sees a value that another statement stored after them. -/
def leavesOut (source : Code) : List Obligation :=
  let old := source.sites c.sizes
  let each := List.range old.length
  let out := fun k => c.gone.contains (old.getD k default).stmt.label
  plain "a bound, a guard or an assumption uses a loop that is not around it"
    (source.scoped c.sizes && c.given.scoped c.sizes) ++
  plain "a statement that is left out stores in an array that is kept"
    (each.all fun k => !out k || c.fills.contains (old.getD k default).stmt.write.array) ++
  each.flatMap (fun k => if out k then [] else
    let s := old.getD k default
    let p := first (c.sizes + s.depth)
    (List.range s.stmt.value.reads.length).flatMap fun n =>
      let a := s.stmt.value.reads.getD n default
      if c.fills.contains a.array then
        ⟨c.sizes + s.depth, c.given :: s.conds.map (·.at p),
          [⟨told k s!"every value of {a.array} is stored before it is read by old statement",
            [], c.stored old k n fun _ _ => .yes⟩]⟩ ::
        each.flatMap fun j =>
          let t := old.getD j default
          let q := second c.sizes s.depth
          if out j ∧ t.stmt.write.array = a.array ∧
              t.stmt.write.index.length = a.index.length then
            [⟨c.sizes + s.depth + t.depth,
              c.given :: s.conds.map (·.at p) ++ t.conds.map (·.at q),
              (cases (t.time.map (·.at q)) (s.time.map (·.at p))).map fun was =>
                ⟨told k (told j s!"{a.array} is stored again between old statements"),
                  equal (t.stmt.write.index.map (·.at q)) (a.index.map (·.at p)) ++ was,
                  c.stored old k n fun x r =>
                    any ((cases (t.time.map (·.at q)) (x.time.map (·.at r))).map all)⟩⟩]
          else []
      else [])

/-- The moves can be made one after another, `n` variables being known. -/
def canMove : List Move → Code → Nat → Bool
  | [], _, _ => true
  | x :: xs, code, n =>
    code.movable x.name x.array x.exact n && canMove xs (code.inPlace x.name) n

def moved : List Move → Code → Code
  | [], code => code
  | x :: xs, code => moved xs (code.inPlace x.name)

/-- The old program without what is left out, and with its sums where they are stored. -/
def middle (source : Code) : Code := moved c.moves (source.without c.gone)

/-- Everything a certificate leaves to prove. -/
def obligations (source target : Code) : List Obligation :=
  (if c.gone.isEmpty then [] else c.leavesOut source) ++
  plain "a sum cannot be added up where it is stored"
    (canMove c.moves (source.without c.gone) c.sizes) ++
  c.reorders (c.middle source) target

/-- What the arithmetic has to allow. -/
structure Allows (I : Interp V) : Prop where
  sums : ∀ a ∈ c.allSums, Exact I a
  moves : ∀ x ∈ c.moves, Moves I x.name x.array x.exact

/-- The scratch arrays that the two programs may leave with other values. -/
def scratch : List String := c.fills ++ c.moves.map (·.name)

/-- Nothing but the order is changed. -/
def onlyOrders : Bool :=
  c.gone.isEmpty && c.fills.isEmpty && c.moves.isEmpty && c.sums.isEmpty && c.atomic.isEmpty

/-! ## That it is enough -/

section
variable {c} {source target : Code} {e : Env}

/-- The old loops at the sizes and new loops `f`. -/
def loops (c : Certificate) (i : Nat) (f : Env) : Env := (c.origin i).loops.map (·.eval f)

theorem at_eval {ls : List Ix} {p : Place} {l f : Env} (h : p.Gives l f) :
    (ls.map (·.at p)).map (·.eval l) = ls.map (·.eval f) := by
  simp [Ix.eval_at h, Function.comp_def]

/-- The sizes, and other loops given in the ones at `p`. -/
theorem mapped_gives {ls : List Ix} {p : Place} {e l f : Env} {n : Nat} (he : e.length = n)
    (h : p.Gives (e ++ l) f) : Place.Gives (fun k => bif Nat.blt k n then .var k
      else (ls.getD (k - n) (.const 0)).at p) (e ++ l) (e ++ ls.map (·.eval f)) := by
  intro k
  subst he
  by_cases hk : k < e.length
  · dsimp only
    rw [below hk]
    simp [Ix.eval, List.getD_eq_getElem?_getD, List.getElem?_append_left hk]
  · have h1 : e.length ≤ k := Nat.le_of_not_lt hk
    simp only [beyond hk, Ix.eval_at h, List.getD_eq_getElem?_getD, List.getElem?_append_right h1,
      List.getElem?_map]
    cases ls[k - e.length]? <;> rfl

theorem back_gives {i : Nat} {p : Place} {e l f : Env} (he : e.length = c.sizes)
    (h : p.Gives (e ++ l) f) : (c.back i p).Gives (e ++ l) (e ++ c.loops i f) :=
  mapped_gives he h

theorem conds_at {cs : List Cond} {p : Place} {l f : Env} (h : p.Gives l f) :
    (∀ x ∈ cs.map (·.at p), x.Holds l) ↔ ∀ x ∈ cs, x.eval f = true := by
  simp [Cond.holds_iff, Cond.eval_at h]

theorem cond_at {x : Cond} {p : Place} {l f : Env} (h : p.Gives l f) :
    (x.at p).Holds l ↔ x.eval f = true := by simp [Cond.holds_iff, Cond.eval_at h]

/-- Two events are concurrent atomic updates on an array in `atomic`. -/
def AtomicPair (atomic : List String) (x y : Event) : Prop :=
  x.write.array ∈ atomic ∧ x.adds = true ∧ y.adds = true ∧ x.write = y.write

/-- If every obligation holds, the new program is a legal reordering of the old one,
    at every size that `given` allows. The second part says that two instances that share
    a cell never run at the same time, except atomic updates on arrays in `atomic`. -/
theorem reorders_sound (h : ∀ o ∈ c.reorders source target, o.Holds)
    (he : e.length = c.sizes) (hg : c.given.eval e = true) :
    Legal source target e (Needed c.allSums) ∧
    ∀ p ∈ target.trace e, ∀ q ∈ target.trace e, Conflict p.2 q.2 →
      ¬ AtomicPair c.atomic p.2 q.2 → p.2 ≠ q.2 →
      before p.1 q.1 = true ∨ before q.1 p.1 = true := by
  simp only [reorders, shapes, List.mem_append, or_imp, forall_and] at h
  obtain ⟨⟨⟨⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩, h7⟩, h8⟩ := h
  have around := plain_holds h1
  simp only [Bool.and_eq_true] at around
  have hg'' : ∀ w, c.given.Holds (e ++ w) := fun w => by
    rw [Cond.holds_iff, Cond.eval_scoped (by rw [he]; exact around.2)]; exact hg
  have nodup := of_decide_eq_true (plain_holds h2)
  generalize hS : source.sites c.sizes = S at *
  generalize hT : target.sites c.sizes = T at *
  have memS : ∀ {p}, p ∈ source.trace e ↔ _ := fun {p} =>
    Code.mem_trace (code := source) (e := e) (p := p) (by rw [he]; exact around.1.1)
  have memT : ∀ {p}, p ∈ target.trace e ↔ _ := fun {p} =>
    Code.mem_trace (code := target) (e := e) (p := p) (by rw [he]; exact around.1.2)
  rw [he, hS] at memS
  rw [he, hT] at memT
  -- the same, by the number of the assignment
  have getS : ∀ s ∈ S, ∃ k < S.length, S.getD k default = s := fun s hs => by
    obtain ⟨k, hk, rfl⟩ := List.mem_iff_getElem.mp hs; exact ⟨k, hk, by simp [hk]⟩
  have getT : ∀ t ∈ T, ∃ k < T.length, T.getD k default = t := fun t ht => by
    obtain ⟨k, hk, rfl⟩ := List.mem_iff_getElem.mp ht; exact ⟨k, hk, by simp [hk]⟩
  have inS : ∀ k < S.length, S.getD k default ∈ S := fun k hk => by simp [hk]
  have inT : ∀ k < T.length, T.getD k default ∈ T := fun k hk => by simp [hk]
  have points : ∀ k < S.length,
      (S.getD k default).stmt.point = vars c.sizes (S.getD k default).depth := fun k hk =>
    of_decide_eq_true (plain_holds fun o ho =>
      h3 o (List.mem_flatMap.mpr ⟨k, List.mem_range.mpr hk, ho⟩))
  have origins : ∀ i < T.length, (c.origin i).site < S.length ∧
      (c.origin i).loops.length = (c.old S i).depth := fun i hi =>
    of_decide_eq_true (plain_holds fun o ho =>
      h4 o (List.mem_flatMap.mpr ⟨i, List.mem_range.mpr hi, ho⟩))
  -- the label and the point of an old instance say which one it is
  have one : ∀ k < S.length, ∀ k' < S.length, ∀ v v' : Env,
      v.length = (S.getD k default).depth → v'.length = (S.getD k' default).depth →
      (S.getD k default).stmt.event (e ++ v) = (S.getD k' default).stmt.event (e ++ v') →
      k = k' ∧ v = v' := by
    intro k hk k' hk' v v' hv hv' h
    simp only [Stmt.event, Event.mk.injEq] at h
    have hkk : k = k' := by
      have differ := List.pairwise_iff_getElem.mp nodup
      have hl := h.1
      simp only [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem, hk, hk',
        Option.getD_some] at hl
      rcases Nat.lt_trichotomy k k' with hlt | rfl | hlt
      · have := differ k k' (by simpa using hk) (by simpa using hk') hlt
        simp only [List.getElem_map] at this
        exact (this hl).elim
      · rfl
      · have := differ k' k (by simpa using hk') (by simpa using hk) hlt
        simp only [List.getElem_map] at this
        exact (this hl.symm).elim
    subst hkk
    have h2 := h.2.1
    rw [points k hk] at h2
    have a := vars_eval e v []
    have b := vars_eval e v' []
    simp only [List.append_nil, he, hv, hv'] at a b
    exact ⟨rfl, a.symm.trans (h2.trans b)⟩
  -- a new instance is an old one
  have down : ∀ i < T.length, ∀ w : Env, w.length = (T.getD i default).depth →
      (∀ x ∈ (T.getD i default).conds, x.eval (e ++ w) = true) →
      (c.loops i (e ++ w)).length = (c.old S i).depth ∧
      (∀ x ∈ (c.old S i).conds, x.eval (e ++ c.loops i (e ++ w)) = true) ∧
      (T.getD i default).stmt.event (e ++ w) =
        (c.old S i).stmt.event (e ++ c.loops i (e ++ w)) := by
    intro i hi w hw hc
    have hp : (first (c.sizes + (T.getD i default).depth)).Gives (e ++ w) (e ++ w) := by
      simpa using first_gives (e := e ++ w) (v := []) (by simp [he, hw])
    have hq := back_gives (i := i) he hp
    have h := fun o ho => h5 o (List.mem_flatMap.mpr ⟨i, List.mem_range.mpr hi, ho⟩)
    simp only [comesFrom] at h
    split at h
    · exact absurd (plain_holds h) (by simp)
    · rename_i same hs
      have := h _ List.mem_cons_self (e ++ w) (by simp [he, hw]) (by
        simp only [List.mem_cons, forall_eq_or_imp]
        exact ⟨hg'' _, (conds_at hp).mpr hc⟩) _ List.mem_cons_self (by simp)
      simp only [all_holds, List.mem_append, or_imp, forall_and] at this
      refine ⟨by simp [loops, (origins i hi).2], (conds_at hq).mp this.1, ?_⟩
      have := Stmt.agree_event hs this.2
      rwa [Stmt.event_at hp, Stmt.event_at hq] at this
  -- an old instance is one of the new ones
  have up : ∀ k < S.length, ∀ v : Env, v.length = (S.getD k default).depth →
      (∀ x ∈ (S.getD k default).conds, x.eval (e ++ v) = true) →
      ∃ i < T.length, ∃ w : Env, w.length = (T.getD i default).depth ∧
        (∀ x ∈ (T.getD i default).conds, x.eval (e ++ w) = true) ∧
        (c.origin i).site = k ∧ c.loops i (e ++ w) = v := by
    intro k hk v hv hc
    have hp : (first (c.sizes + (S.getD k default).depth)).Gives (e ++ v) (e ++ v) := by
      simpa using first_gives (e := e ++ v) (v := []) (by simp [he, hv])
    have := h6 _ (List.mem_map.mpr ⟨k, List.mem_range.mpr hk, rfl⟩) (e ++ v)
      (by simp [stillRuns, he, hv]) (by
        simp only [stillRuns, List.mem_cons, forall_eq_or_imp]
        exact ⟨hg'' _, (conds_at hp).mpr hc⟩) _ List.mem_cons_self (by simp)
    simp only [any_holds, List.mem_map] at this
    obtain ⟨_, ⟨x, _, rfl⟩, h⟩ := this
    split at h
    · rename_i hx
      obtain ⟨hx1, hx2, hx3, hx4⟩ := hx
      simp only [all_holds, List.mem_append, List.mem_cons, or_imp, forall_and,
        forall_eq] at h
      have hq := mapped_gives (ls := x.loops) he hp
      refine ⟨x.site, hx1, x.loops.map (·.eval (e ++ v)), by simpa using hx3,
        (conds_at hq).mp h.1.2, hx2, ?_⟩
      have h3 := (equal_holds (by simp [vars, hx4])).mp h.2
      have h4 := vars_eval e v []
      simp only [List.append_nil, he, hv] at h4
      rw [at_eval hq, h4] at h3
      exact h3
    · exact (Cond.not_no h).elim
  -- and only one
  have once : ∀ i j, i ≤ j → j < T.length → ∀ w w' : Env,
      w.length = (T.getD i default).depth → w'.length = (T.getD j default).depth →
      (∀ x ∈ (T.getD i default).conds, x.eval (e ++ w) = true) →
      (∀ x ∈ (T.getD j default).conds, x.eval (e ++ w') = true) →
      (c.origin i).site = (c.origin j).site →
      c.loops i (e ++ w) = c.loops j (e ++ w') → i = j ∧ w = w' := by
    intro i j hij hj w w' hw hw' hc hc' hs hl
    have hp : (first (c.sizes + (T.getD i default).depth)).Gives (e ++ (w ++ w')) (e ++ w) := by
      simpa using first_gives (e := e ++ w) (v := w') (by simp [he, hw])
    have hq := second_gives (w := w') he hw
    have h := fun o ho => h7 o (List.mem_flatMap.mpr ⟨j, List.mem_range.mpr hj,
      List.mem_flatMap.mpr ⟨i, List.mem_range.mpr (Nat.lt_succ_of_le hij), ho⟩⟩)
    simp only [runsOnce, hs, if_true] at h
    have olds : (c.origin i).loops.length = (c.origin j).loops.length := by
      rw [(origins i (Nat.lt_of_le_of_lt hij hj)).2, (origins j hj).2, old, old, hs]
    have := h _ List.mem_cons_self (e ++ (w ++ w')) (by simp [he, hw, hw', Nat.add_assoc]) (by
      simp only [List.mem_cons, List.mem_append, or_imp, forall_and, forall_eq]
      exact ⟨⟨hg'' _, (conds_at hp).mpr hc⟩, (conds_at hq).mpr hc'⟩) _ List.mem_cons_self (by
      rw [equal_holds (by simpa using olds), at_eval hp, at_eval hq]
      exact hl)
    split at this
    · rename_i hij
      subst hij
      rw [all_holds, equal_holds (by simp [vars])] at this
      have a := vars_eval e w w'
      have b := vars_eval (e ++ w) w' []
      simp only [List.length_append, List.append_nil, List.append_assoc, he, hw, hw'] at a b
      exact ⟨rfl, a.symm.trans (this.trans b)⟩
    · exact (Cond.not_no this).elim
  have nodupS : ((source.trace e).map (·.2)).Nodup := by
    refine Code.trace_nodup ?_
    rintro _ hp _ hq hlt heq
    obtain ⟨s, hs, v, hv, _, rfl⟩ := memS.mp hp
    obtain ⟨t, ht, w, hw, _, rfl⟩ := memS.mp hq
    obtain ⟨k, hk, rfl⟩ := getS s hs
    obtain ⟨k', hk', rfl⟩ := getS t ht
    obtain ⟨rfl, rfl⟩ := one k hk k' hk' v w hv hw heq
    exact earlier_asymm hlt hlt
  have nodupT : ((target.trace e).map (·.2)).Nodup := by
    refine Code.trace_nodup ?_
    rintro _ hp _ hq hlt heq
    obtain ⟨s, hs, v, hv, hc, rfl⟩ := memT.mp hp
    obtain ⟨t, ht, w, hw, hd, rfl⟩ := memT.mp hq
    obtain ⟨i, hi, rfl⟩ := getT s hs
    obtain ⟨j, hj, rfl⟩ := getT t ht
    obtain ⟨a1, _, a3⟩ := down i hi v hv hc
    obtain ⟨b1, _, b3⟩ := down j hj w hw hd
    obtain ⟨hk, hl⟩ := one _ (origins i hi).1 _ (origins j hj).1 _ _ a1 b1
      (a3.symm.trans (heq.trans b3))
    have : i = j ∧ v = w := by
      rcases Nat.le_total i j with hij | hij
      · exact once i j hij hj v w hv hw hc hd hk hl
      · have := once j i hij hi w v hw hv hd hc hk.symm hl.symm
        exact ⟨this.1.symm, this.2.symm⟩
    obtain ⟨rfl, rfl⟩ := this
    exact earlier_asymm hlt hlt
  have same : ∀ x, x ∈ (source.trace e).map (·.2) ↔ x ∈ (target.trace e).map (·.2) := by
    intro x
    simp only [List.mem_map]
    constructor
    · rintro ⟨_, hp, rfl⟩
      obtain ⟨s, hs, v, hv, hc, rfl⟩ := memS.mp hp
      obtain ⟨k, hk, rfl⟩ := getS s hs
      obtain ⟨i, hi, w, hw, hd, rfl, rfl⟩ := up k hk v hv hc
      exact ⟨_, memT.mpr ⟨_, inT i hi, w, hw, hd, rfl⟩, (down i hi w hw hd).2.2⟩
    · rintro ⟨_, hp, rfl⟩
      obtain ⟨t, ht, w, hw, hd, rfl⟩ := memT.mp hp
      obtain ⟨i, hi, rfl⟩ := getT t ht
      obtain ⟨h1, h2, h3⟩ := down i hi w hw hd
      exact ⟨_, memS.mpr ⟨_, inS _ (origins i hi).1, _, h1, h2, rfl⟩, h3.symm⟩
  have both : ∀ p ∈ source.trace e, ∀ q ∈ source.trace e,
      earlier p.1 q.1 = true → Conflict p.2 q.2 →
      ∀ p' ∈ target.trace e, ∀ q' ∈ target.trace e, p'.2 = p.2 → q'.2 = q.2 →
        (Needed c.allSums p.2 q.2 → before p'.1 q'.1 = true) ∧
        (¬ AtomicPair c.atomic p.2 q.2 →
          before p'.1 q'.1 = true ∨ before q'.1 p'.1 = true) := by
    rintro _ hp _ hq hlt hc _ hp' _ hq' ep eq
    obtain ⟨s, hs, v, hv, _, rfl⟩ := memS.mp hp
    obtain ⟨t, ht, v', hv', _, rfl⟩ := memS.mp hq
    obtain ⟨k, hk, rfl⟩ := getS s hs
    obtain ⟨k', hk', rfl⟩ := getS t ht
    obtain ⟨s, hs, w, hw, hd, rfl⟩ := memT.mp hp'
    obtain ⟨t, ht, w', hw', hd', rfl⟩ := memT.mp hq'
    obtain ⟨i, hi, rfl⟩ := getT s hs
    obtain ⟨j, hj, rfl⟩ := getT t ht
    obtain ⟨a1, _, a3⟩ := down i hi w hw hd
    obtain ⟨b1, _, b3⟩ := down j hj w' hw' hd'
    obtain ⟨rfl, rfl⟩ := one _ (origins i hi).1 _ hk _ _ a1 hv (a3.symm.trans ep)
    obtain ⟨rfl, rfl⟩ := one _ (origins j hj).1 _ hk' _ _ b1 hv' (b3.symm.trans eq)
    rw [← ep, ← eq] at hc ⊢
    have hP : (first (c.sizes + (T.getD i default).depth)).Gives (e ++ (w ++ w')) (e ++ w) := by
      simpa using first_gives (e := e ++ w) (v := w') (by simp [he, hw])
    have hQ := second_gives (w := w') he hw
    have marks : ∀ (ts : List Mark) (p : Place) (l f : Env), p.Gives l f →
        (ts.map (·.at p)).map (Mark.eval l) = ts.map (Mark.eval f) := by
      intro ts p l f h
      simp only [List.map_map, List.map_inj_left]
      intro m _
      cases m <;> simp [Mark.at, Mark.eval, Ix.eval_at h]
    have hlt' := hlt
    simp only [Site.run, Site.time_at] at hlt'
    rw [← marks _ _ _ _ (back_gives he hP), ← marks _ _ _ _ (back_gives he hQ)] at hlt'
    obtain ⟨was, hwas, hcase⟩ := cases_holds hlt'
    have holds := h8 _ (List.mem_flatMap.mpr ⟨i, List.mem_range.mpr hi, List.mem_map.mpr
      ⟨j, List.mem_range.mpr hj, rfl⟩⟩) (e ++ (w ++ w'))
      (by simp [inOrder, he, hw, hw', Nat.add_assoc]) (by
        simp only [inOrder, List.mem_cons, List.mem_append, or_imp, forall_and, forall_eq]
        exact ⟨⟨hg'' _, (conds_at hP).mpr hd⟩, (conds_at hQ).mpr hd'⟩)
    have needed : (∃ p ∈ (T.getD i default).stmt.needed c.allSums (T.getD j default).stmt,
        p.1.index.length = p.2.index.length ∧
        p.1.index.map (·.eval (e ++ w)) = p.2.index.map (·.eval (e ++ w'))) →
        before ((T.getD i default).run (e ++ w)).1 ((T.getD j default).run (e ++ w')).1
          = true := by
      rintro ⟨⟨a, b⟩, hab, hlen, hcell⟩
      have := holds _ (List.mem_append_left _
        (List.mem_flatMap.mpr ⟨(a, b), hab, List.mem_map_of_mem hwas⟩)) (by
        simp only [List.mem_append, or_imp, forall_and]
        refine ⟨?_, hcase⟩
        rw [equal_holds (by simpa using hlen), at_eval hP, at_eval hQ]
        exact hcell)
      have := kept_before this
      rwa [marks _ _ _ _ hP, marks _ _ _ _ hQ] at this
    refine ⟨fun h => needed (Stmt.needed_complete h), fun hna => ?_⟩
    by_cases hf : (T.getD i default).stmt.free c.sums (T.getD j default).stmt = true
    · have hf' := hf
      simp only [Stmt.free, Bool.and_eq_true, decide_eq_true_eq] at hf'
      have hw := Stmt.adds_conflict hf'.1.1.2 hf'.1.2 hf'.2 hc
      simp only [Stmt.event, Access.eval, Cell.mk.injEq] at hw
      have hlen : (T.getD i default).stmt.write.index.length =
          (T.getD j default).stmt.write.index.length := by
        simpa using congrArg List.length hw.2
      have := holds _ (List.mem_append_right _ (by
        rw [if_pos ⟨hf, hlen⟩]; exact List.mem_map_of_mem hwas)) (by
        simp only [List.mem_append, or_imp, forall_and]
        refine ⟨?_, hcase⟩
        rw [equal_holds (by simpa using hlen), at_eval hP, at_eval hQ]
        exact hw.2)
      refine this.imp (fun h => ?_) (fun h => ?_) <;>
      · have := kept_before h
        rwa [marks _ _ _ _ hP, marks _ _ _ _ hQ] at this
    · by_cases hfa : (T.getD i default).stmt.free c.atomic (T.getD j default).stmt = true
      · simp only [Stmt.free, Bool.and_eq_true, decide_eq_true_eq, List.contains_eq_mem] at hfa
        exact (hna ⟨hfa.1.1.1, Stmt.adds_event hfa.1.1.2 _, Stmt.adds_event hfa.1.2 _,
          Stmt.adds_conflict hfa.1.1.2 hfa.1.2 hfa.2 hc⟩).elim
      · have hnotall : (T.getD i default).stmt.free c.allSums (T.getD j default).stmt = false := by
          cases htrue : (T.getD i default).stmt.free c.allSums (T.getD j default).stmt with
          | false => rfl
          | true =>
            exfalso
            simp only [Stmt.free, allSums, Bool.and_eq_true, decide_eq_true_eq,
              List.contains_eq_mem, List.mem_append] at htrue
            rcases htrue.1.1.1 with hs | ha
            · exact hf (by
                simp only [Stmt.free, Bool.and_eq_true, decide_eq_true_eq, List.contains_eq_mem]
                exact ⟨⟨⟨hs, htrue.1.1.2⟩, htrue.1.2⟩, htrue.2⟩)
            · exact hfa (by
                simp only [Stmt.free, Bool.and_eq_true, decide_eq_true_eq, List.contains_eq_mem]
                exact ⟨⟨⟨ha, htrue.1.1.2⟩, htrue.1.2⟩, htrue.2⟩)
        refine .inl (needed ?_)
        simp only [Stmt.needed, hnotall]
        exact Stmt.conflicts_complete hc
  refine ⟨⟨nodupS, nodupT, same, fun p hp q hq h hn p' hp' q' hq' ep eq =>
    (both p hp q hq h hn.1 p' hp' q' hq' ep eq).1 hn⟩, fun p' hp' q' hq' hc hna hne => ?_⟩
  obtain ⟨p, hp, ep⟩ := List.mem_map.mp ((same p'.2).mpr (List.mem_map_of_mem hp'))
  obtain ⟨q, hq, eq⟩ := List.mem_map.mp ((same q'.2).mpr (List.mem_map_of_mem hq'))
  have hpq : p ≠ q := fun h => hne (ep.symm.trans (h ▸ eq))
  have turn : ∀ {x y : Event}, Conflict x y → Conflict y x := fun h =>
    h.elim (fun h => .inl h.symm) (fun h => .inr (h.symm))
  have turnA : ∀ {x y : Event}, AtomicPair c.atomic x y → AtomicPair c.atomic y x :=
    fun ⟨h1, h2, h3, h4⟩ => ⟨h4 ▸ h1, h3, h2, h4.symm⟩
  rw [← ep, ← eq] at hc hna
  rcases precedes_or hp hq hpq with hs | hs
  · have := (source.trace_earlier e).sublist hs
    simp only [List.pairwise_cons, List.mem_singleton, forall_eq] at this
    exact (both p hp q hq this.1 hc p' hp' q' hq' ep.symm eq.symm).2 hna
  · have := (source.trace_earlier e).sublist hs
    simp only [List.pairwise_cons, List.mem_singleton, forall_eq] at this
    exact (both q hq p hp this.1 (turn hc) q' hq' p' hp' eq.symm ep.symm).2
      (fun ha => hna (turnA ha)) |>.symm

/-- What is left out changes only the arrays in `fills`. -/
theorem leavesOut_sound (h : ∀ o ∈ c.leavesOut source, o.Holds)
    (he : e.length = c.sizes) (hg : c.given.eval e = true) {V : Type} (I : Interp V)
    (m : Mem V) :
    Mem.Same c.fills (source.exec I e m) ((source.without c.gone).exec I e m) := by
  simp only [leavesOut, List.mem_append, or_imp, forall_and] at h
  obtain ⟨⟨h1, h2⟩, h3⟩ := h
  have around := plain_holds h1
  simp only [Bool.and_eq_true] at around
  have hg'' : ∀ w, c.given.Holds (e ++ w) := fun w => by
    rw [Cond.holds_iff, Cond.eval_scoped (by rw [he]; exact around.2)]; exact hg
  have arrays := plain_holds h2
  simp only [List.all_eq_true, List.mem_range, Bool.or_eq_true, Bool.not_eq_true'] at arrays
  generalize hS : source.sites c.sizes = S at *
  have memS : ∀ {p}, p ∈ source.trace e ↔ _ := fun {p} =>
    Code.mem_trace (code := source) (e := e) (p := p) (by rw [he]; exact around.1)
  rw [he, hS] at memS
  have getS : ∀ s ∈ S, ∃ k < S.length, S.getD k default = s := fun s hs => by
    obtain ⟨k, hk, rfl⟩ := List.mem_iff_getElem.mp hs; exact ⟨k, hk, by simp [hk]⟩
  have inS : ∀ k < S.length, S.getD k default ∈ S := fun k hk => by simp [hk]
  have marks : ∀ (ts : List Mark) (p : Place) (l f : Env), p.Gives l f →
      (ts.map (·.at p)).map (Mark.eval l) = ts.map (Mark.eval f) := by
    intro ts p l f h
    simp only [List.map_map, List.map_inj_left]
    intro m _
    cases m <;> simp [Mark.at, Mark.eval, Ix.eval_at h]
  have sooner : ∀ {l f g : Env} {p q : Place} {s t : Site}, p.Gives l f → q.Gives l g →
      (any ((cases (s.time.map (·.at p)) (t.time.map (·.at q))).map all)).Holds l →
      earlier (s.run f).1 (t.run g).1 = true := by
    intro l f g p q s t hp hq h
    rw [any_holds] at h
    obtain ⟨_, hx, h⟩ := h
    obtain ⟨cs, hcs, rfl⟩ := List.mem_map.mp hx
    have := cases_earlier ⟨cs, hcs, all_holds.mp h⟩
    rwa [marks _ _ _ _ hp, marks _ _ _ _ hq] at this
  have reads : ∀ {r : Time × Event} {cell : Cell}, r ∈ source.trace e →
      cell ∈ r.2.value.reads → ∃ k < S.length, ∃ v : Env,
        v.length = (S.getD k default).depth ∧
        (∀ x ∈ (S.getD k default).conds, x.eval (e ++ v) = true) ∧
        ∃ (n : Nat) (hn : n < (S.getD k default).stmt.value.reads.length),
          (S.getD k default).stmt.value.reads.getD n default =
            (S.getD k default).stmt.value.reads[n] ∧
          (S.getD k default).stmt.value.reads[n].eval (e ++ v) = cell ∧
          (S.getD k default).run (e ++ v) = r := by
    intro r cell hr hcell
    obtain ⟨s, hs, v, hv, hc, rfl⟩ := memS.mp hr
    obtain ⟨k, hk, rfl⟩ := getS s hs
    simp only [Site.run, Stmt.event, Expr.reads_map, List.mem_map] at hcell
    obtain ⟨a, ha, rfl⟩ := hcell
    obtain ⟨n, hn, rfl⟩ := List.mem_iff_getElem.mp ha
    exact ⟨k, hk, v, hv, hc, n, hn, (List.getElem_eq_getD default).symm, rfl, rfl⟩
  have wrote : ∀ {k n : Nat} {v u : Env} {a : Access} {more : Site → Place → Cond},
      (first (c.sizes + (S.getD k default).depth)).Gives (e ++ u) (e ++ v) →
      (S.getD k default).stmt.value.reads.getD n default = a →
      (c.stored S k n more).Holds (e ++ u) →
      ∃ (t : Site) (q : Place) (g : Env), q.Gives (e ++ u) g ∧ t.run g ∈ source.trace e ∧
        c.gone.contains (t.run g).2.label = false ∧ (t.run g).2.write = a.eval (e ++ v) ∧
        earlier (t.run g).1 ((S.getD k default).run (e ++ v)).1 = true ∧
        (more t q).Holds (e ++ u) := by
    intro k n v u a more hp hget h
    simp only [stored, hget, any_holds, List.mem_flatMap, List.mem_map] at h
    obtain ⟨_, ⟨_, _, x, _, rfl⟩, h⟩ := h
    split at h
    · rename_i hx
      obtain ⟨hx1, hx2, hx3, hx4, hx5⟩ := hx
      simp only [all_holds, List.mem_append, List.mem_cons, or_imp, forall_and,
        forall_eq, List.not_mem_nil, false_imp_iff, and_true] at h
      have hq := mapped_gives (ls := x.loops) he hp
      refine ⟨S.getD x.site default, _, e ++ x.loops.map (·.eval (e ++ v)), hq,
        memS.mpr ⟨_, inS _ hx1, _, by simpa using hx3, (conds_at hq).mp h.1.1.2, rfl⟩,
        by simpa [Site.run, Stmt.event] using hx2, ?_, sooner hq hp h.2.1, h.2.2⟩
      have := (equal_holds (by simpa using hx5)).mp h.1.2
      rw [at_eval hq, at_eval hp] at this
      simp only [Site.run, Stmt.event, Access.eval, hx4, this]
    · exact (Cond.not_no h).elim
  rw [Code.exec_eq, Code.exec_eq, Code.trace_without]
  refine runAll_without I c.fills (fun x => c.gone.contains x.label) _
    (source.trace_earlier e) ?_ ?_ ?_ m
  · intro p hp hgone
    obtain ⟨s, hs, v, _, _, rfl⟩ := memS.mp hp
    obtain ⟨k, hk, rfl⟩ := getS s hs
    rcases arrays k hk with h | h
    · simp only [Site.run, Stmt.event] at hgone
      rw [h] at hgone; cases hgone
    · simpa [Site.run, Stmt.event, Access.eval] using h
  · intro r hr hstay cell hcell hfill
    obtain ⟨k, hk, v, hv, hc, n, hn, hget, rfl, rfl⟩ := reads hr hcell
    have hp : (first (c.sizes + (S.getD k default).depth)).Gives (e ++ v) (e ++ v) := by
      simpa using first_gives (e := e ++ v) (v := []) (by simp [he, hv])
    have hstay' : c.gone.contains (S.getD k default).stmt.label = false := hstay
    have := h3 _ (List.mem_flatMap.mpr ⟨k, List.mem_range.mpr hk, by
      rw [if_neg (by simp only [hstay']; exact Bool.false_ne_true)]
      exact List.mem_flatMap.mpr ⟨n, List.mem_range.mpr hn, by
        rw [hget, if_pos (by simpa [Access.eval] using hfill)]
        exact List.mem_cons_self⟩⟩)
      (e ++ v) (by simp [he, hv]) (by
        simp only [List.mem_cons, forall_eq_or_imp]
        exact ⟨hg'' _, (conds_at hp).mpr hc⟩) _ List.mem_cons_self (by simp)
    obtain ⟨t, q, g, hq, ht, h1, h2, h3, _⟩ := wrote (more := fun _ _ => .yes) hp hget this
    exact ⟨_, ht, h1, h2, h3⟩
  · intro r hr hstay cell hcell hfill g hg' hgone hw hlt
    obtain ⟨k, hk, v, hv, hc, n, hn, hget, rfl, rfl⟩ := reads hr hcell
    have hstay' : c.gone.contains (S.getD k default).stmt.label = false := hstay
    obtain ⟨t, ht, w, hw', hd, rfl⟩ := memS.mp hg'
    obtain ⟨j, hj, rfl⟩ := getS t ht
    simp only [Site.run, Stmt.event, Access.eval, Cell.mk.injEq] at hgone hw
    have hlen : (S.getD j default).stmt.write.index.length =
        (S.getD k default).stmt.value.reads[n].index.length := by
      simpa using congrArg List.length hw.2
    have hP : (first (c.sizes + (S.getD k default).depth)).Gives (e ++ (v ++ w)) (e ++ v) := by
      simpa using first_gives (e := e ++ v) (v := w) (by simp [he, hv])
    have hQ := second_gives (w := w) he hv
    have hlt' : earlier ((S.getD j default).run (e ++ w)).1
        ((S.getD k default).run (e ++ v)).1 = true := hlt
    simp only [Site.run, Site.time_at] at hlt'
    rw [← marks _ _ _ _ hQ, ← marks _ _ _ _ hP] at hlt'
    obtain ⟨was, hwas, hcase⟩ := cases_holds hlt'
    have holds := h3 _ (List.mem_flatMap.mpr ⟨k, List.mem_range.mpr hk, by
      rw [if_neg (by simp only [hstay']; exact Bool.false_ne_true)]
      exact List.mem_flatMap.mpr ⟨n, List.mem_range.mpr hn, by
        rw [hget, if_pos (by simpa [Access.eval] using hfill)]
        exact List.mem_cons_of_mem _ (List.mem_flatMap.mpr ⟨j, List.mem_range.mpr hj, by
          rw [if_pos ⟨hgone, hw.1, hlen⟩]; exact List.mem_cons_self⟩)⟩⟩)
      (e ++ (v ++ w)) (by simp [he, hv, hw', Nat.add_assoc]) (by
        simp only [List.mem_cons, List.mem_append, or_imp, forall_and, forall_eq]
        exact ⟨⟨hg'' _, (conds_at hP).mpr hc⟩, (conds_at hQ).mpr hd⟩)
    have := holds _ (List.mem_map.mpr ⟨was, hwas, rfl⟩) (by
        simp only [List.mem_append, or_imp, forall_and]
        refine ⟨?_, hcase⟩
        rw [equal_holds (by simpa using hlen), at_eval hP, at_eval hQ]
        exact hw.2)
    dsimp only at this
    obtain ⟨t, q, g, hq, ht, h1, h2, h3, h4⟩ :=
      wrote (k := k) (n := n) (v := v) (u := v ++ w) hP hget this
    exact ⟨_, ht, h1, h2, h3, sooner hQ hq h4⟩

theorem moved_same {V : Type} (I : Interp V) (xs : List Move)
    (allowed : ∀ x ∈ xs, Moves I x.name x.array x.exact) (code : Code) (n : Nat)
    (h : canMove xs code n = true) (he : e.length = n) (m : Mem V) :
    Mem.Same (xs.map (·.name)) (code.exec I e m) ((moved xs code).exec I e m) := by
  induction xs generalizing code with
  | nil => exact fun _ _ => rfl
  | cons x xs ih =>
    simp only [canMove, Bool.and_eq_true] at h
    have h1 := Code.inPlace_same I (allowed x List.mem_cons_self) code e
      (by rw [he]; exact h.1) m m fun _ _ => rfl
    have h2 := ih (fun y hy => allowed y (List.mem_cons_of_mem _ hy)) (code.inPlace x.name) h.2
    intro cell hc
    simp only [List.map_cons, List.mem_cons, not_or] at hc
    exact (h1 cell (by simpa using hc.1)).trans (h2 cell hc.2)

theorem obligations_split (h : ∀ o ∈ c.obligations source target, o.Holds) :
    (c.gone.isEmpty = false → ∀ o ∈ c.leavesOut source, o.Holds) ∧
    canMove c.moves (source.without c.gone) c.sizes = true ∧
    ∀ o ∈ c.reorders (c.middle source) target, o.Holds := by
  simp only [obligations, List.mem_append, or_imp, forall_and] at h
  exact ⟨fun hg => by simpa [hg] using h.1.1, plain_holds h.1.2, h.2⟩

theorem Code.without_nothing (code : Code) : code.without [] = code := by
  induction code <;> simp_all [Code.without]

/-- Every way the new program may run, from every memory, ends in the memory the old one
    ends in, at every size that `given` allows. The arrays in `scratch` may differ, and
    the arithmetic has to be one that the certificate allows. -/
theorem same_memory_but (h : ∀ o ∈ c.obligations source target, o.Holds)
    (he : e.length = c.sizes) (hg : c.given.eval e = true) {V : Type} (I : Interp V)
    (allowed : c.Allows I) {l : List (Time × Event)} (hl : Linearisation target e l)
    (m : Mem V) : Mem.Same c.scratch (runAll I l m) (source.exec I e m) := by
  obtain ⟨h1, h2, h3⟩ := obligations_split h
  have order := (reorders_sound h3 he hg).1.same_memory_of I
    (Needed.free allowed.sums) hl m
  have moves := moved_same I c.moves allowed.moves _ _ h2 he m
  intro cell hc
  simp only [scratch, List.mem_append, not_or] at hc
  rw [order, middle, ← moves cell hc.2]
  cases hgone : c.gone.isEmpty with
  | true => rw [List.isEmpty_iff.mp hgone, Code.without_nothing]
  | false => exact (leavesOut_sound (h1 hgone) he hg I m cell hc.1).symm

/-- Where only the order changes, every cell is the same, for every meaning of the
    operations. -/
theorem same_memory (h : ∀ o ∈ c.obligations source target, o.Holds)
    (he : e.length = c.sizes) (hg : c.given.eval e = true) (plain : c.onlyOrders = true)
    {V : Type} (I : Interp V) {l : List (Time × Event)} (hl : Linearisation target e l)
    (m : Mem V) : runAll I l m = source.exec I e m := by
  simp only [onlyOrders, Bool.and_eq_true, List.isEmpty_iff] at plain
  obtain ⟨⟨⟨⟨_, h2⟩, h3⟩, h4⟩, h5⟩ := plain
  have := same_memory_but h he hg I ⟨by simp [allSums, h4, h5], by simp [h3]⟩ hl m
  funext cell
  exact this cell (by simp [scratch, h2, h3])

/-- Two instances of the new program that share a cell, one of them writing it, never run
    at the same time, except atomic updates on arrays in `atomic`. -/
theorem one_at_a_time (h : ∀ o ∈ c.obligations source target, o.Holds)
    (he : e.length = c.sizes) (hg : c.given.eval e = true) :
    ∀ p ∈ target.trace e, ∀ q ∈ target.trace e, Conflict p.2 q.2 →
      ¬ AtomicPair c.atomic p.2 q.2 → p.2 ≠ q.2 →
      before p.1 q.1 = true ∨ before q.1 p.1 = true :=
  (reorders_sound (obligations_split h).2.2 he hg).2

end

end Certificate

/-! ## The form a tactic proves

The same statements with a variable for each integer, so that they unfold to plain
arithmetic. -/

def imply (goal : Env → Prop) : List Cond → Env → Prop
  | [], e => goal e
  | c :: cs, e => c.Holds e → imply goal cs e

def claimed : List Claim → Env → Prop
  | [], _ => True
  | x :: xs, e => imply (fun e => x.goal.Holds e) x.given e ∧ claimed xs e

def Every : Nat → (Env → Prop) → Prop
  | 0, P => P []
  | n + 1, P => ∀ x : Int, Every n fun e => P (x :: e)

def Obligation.Open (o : Obligation) : Prop := Every o.vars (imply (claimed o.claims) o.given)

def AllOpen : List Obligation → Prop
  | [] => True
  | o :: os => o.Open ∧ AllOpen os

theorem every {n : Nat} {P : Env → Prop} (h : Every n P) : ∀ e : Env, e.length = n → P e := by
  induction n generalizing P with
  | zero => intro e he; rw [List.eq_nil_of_length_eq_zero he]; exact h
  | succ n ih =>
    intro e he
    cases e with
    | nil => simp at he
    | cons x e => exact ih (h x) e (by simpa using he)

theorem imply_holds {goal : Env → Prop} {cs : List Cond} {e : Env} (h : imply goal cs e)
    (hc : ∀ c ∈ cs, c.Holds e) : goal e := by
  induction cs with
  | nil => exact h
  | cons c cs ih =>
    exact ih (h (hc c List.mem_cons_self)) fun c h => hc c (List.mem_cons_of_mem _ h)

theorem claimed_holds {xs : List Claim} {e : Env} (h : claimed xs e) :
    ∀ x ∈ xs, (∀ c ∈ x.given, c.Holds e) → x.goal.Holds e := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    intro y hy
    rcases List.mem_cons.mp hy with rfl | hy
    · exact fun hc => imply_holds h.1 hc
    · exact ih h.2 y hy

theorem holds_of_open {os : List Obligation} (h : AllOpen os) : ∀ o ∈ os, o.Holds := by
  induction os with
  | nil => simp
  | cons o os ih =>
    intro p hp
    rcases List.mem_cons.mp hp with rfl | hp
    · exact fun e he hc => claimed_holds (imply_holds (every h.1 e he) hc)
    · exact ih h.2 p hp

end Loopty
