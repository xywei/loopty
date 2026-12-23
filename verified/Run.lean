import Program

/-!
Running a program inside Lean's kernel, quickly.

`Code.exec` is the meaning of a program. Its memory is a function, and looking up
a cell runs the program again from the start. `Code.run` keeps the memory in a
search tree instead, and works out every value once. `Code.run_eq` proves that it
finds what `exec` finds. Nothing here has to be believed.
-/

namespace Loopty

variable {V R : Type}

noncomputable section

/-! ## Work it out now

Lean's kernel puts off every calculation until its result is looked at. `Now V`
is a function that looks at a value of type `V` and hands it on. -/

structure Now (V : Type) where
  run : {R : Type} → V → (V → R) → R
  eq : ∀ {R : Type} (v : V) (k : V → R), run v k = k v

def Now.nat : Now Nat where
  run n k := match n with
    | 0 => k 0
    | n + 1 => k (n + 1)
  eq n k := by cases n <;> rfl

def Now.int : Now Int where
  run n k := match n with
    | .ofNat n => Now.nat.run n fun n => k (.ofNat n)
    | .negSucc n => Now.nat.run n fun n => k (.negSucc n)
  eq n k := by cases n <;> simp [Now.eq]

def Now.rat : Now Rat where
  run q k := match q with
    | ⟨.ofNat 0, 0, h, _⟩ => absurd rfl h
    | ⟨.ofNat 0, d + 1, h, c⟩ => k ⟨.ofNat 0, d + 1, h, c⟩
    | ⟨.ofNat (n + 1), 0, h, _⟩ => absurd rfl h
    | ⟨.ofNat (n + 1), d + 1, h, c⟩ => k ⟨.ofNat (n + 1), d + 1, h, c⟩
    | ⟨.negSucc 0, 0, h, _⟩ => absurd rfl h
    | ⟨.negSucc 0, d + 1, h, c⟩ => k ⟨.negSucc 0, d + 1, h, c⟩
    | ⟨.negSucc (n + 1), 0, h, _⟩ => absurd rfl h
    | ⟨.negSucc (n + 1), d + 1, h, c⟩ => k ⟨.negSucc (n + 1), d + 1, h, c⟩
  eq q k := by
    obtain ⟨n, d, h, c⟩ := q
    rcases n with (_ | n) | (_ | n) <;> rcases d with _ | d <;>
      first | exact absurd rfl h | rfl

def Now.option (now : Now V) : Now (Option V) where
  run v k := match v with
    | none => k none
    | some v => now.run v fun v => k (some v)
  eq v k := by cases v <;> simp [now.eq]

/-! ## A memory that can be searched -/

/-- The cells whose key is the number of steps left, then left or right by the
    next binary digit. Cells with the same key share a place. -/
inductive Tree (V : Type) where
  | leaf
  | node (l : Tree V) (here : List (Cell × V)) (r : Tree V)

/-- The digits of a key, lowest first, without the leading one. -/
def digits (n : Nat) : Nat → List Bool :=
  n.rec (fun _ => []) fun _ rest k =>
    (Nat.ble k 1).rec (Nat.beq (Nat.mod k 2) 1 :: rest (Nat.div k 2)) []

def number : List Int → Nat → Nat
  | [], k => k
  | .ofNat i :: l, k => number l (Nat.add (Nat.mul 61 k) (Nat.succ i))
  | .negSucc i :: l, k => number l (Nat.add (Nat.mul 61 k) i)

/-- Where a cell is kept. Any function would do: it only sets the speed. -/
def key (c : Cell) : List Bool := digits (Nat.succ (Nat.log2 (number c.index 1))) (number c.index 1)

def Tree.at : Tree V → List Bool → List (Cell × V)
  | leaf, _ => []
  | node _ here _, [] => here
  | node l _ r, d :: ds => match d with
    | true => l.at ds
    | false => r.at ds

/-- What a cell holds, or `none` where it was never written. -/
def Tree.get (t : Tree (Option V)) (c : Cell) : Option V :=
  ((t.at (key c)).lookup c).getD none

/-- Set one cell of a list, and hand on the new list. -/
def replace (c : Cell) (v : V) : List (Cell × V) → (List (Cell × V) → R) → R
  | [], k => k [(c, v)]
  | p :: l, k => match decide (c = p.1) with
    | true => k ((c, v) :: l)
    | false => replace c v l fun l => k (p :: l)

/-- Set one cell of a tree, and hand on the new tree. -/
def Tree.set (c : Cell) (v : V) : Tree V → List Bool → (Tree V → R) → R
  | leaf, [], k => k (node leaf [(c, v)] leaf)
  | leaf, d :: ds, k => match d with
    | true => set c v leaf ds fun t => k (node t [] leaf)
    | false => set c v leaf ds fun t => k (node leaf [] t)
  | node l here r, [], k => replace c v here fun here => k (node l here r)
  | node l here r, d :: ds, k => match d with
    | true => set c v l ds fun t => k (node t here r)
    | false => set c v r ds fun t => k (node l here t)

theorem replace_eq (c : Cell) (v : V) (l : List (Cell × V)) :
    ∃ l' : List (Cell × V), (∀ {R : Type} (k : List (Cell × V) → R), replace c v l k = k l') ∧
      ∀ c', l'.lookup c' = if c' = c then some v else l.lookup c' := by
  induction l with
  | nil =>
    refine ⟨[(c, v)], fun k => rfl, fun c' => ?_⟩
    by_cases h : c' = c
    · simp [List.lookup, h]
    · simp [List.lookup, h, beq_eq_false_iff_ne.mpr h]
  | cons p l ih =>
    obtain ⟨l', h, h'⟩ := ih
    by_cases hp : c = p.1
    · refine ⟨(c, v) :: l, fun k => by simp [replace, hp], fun c' => ?_⟩
      by_cases h : c' = c
      · simp [List.lookup, h]
      · have : (c' == p.1) = false := by simpa [hp] using h
        simp [List.lookup, h, this, beq_eq_false_iff_ne.mpr h]
    · refine ⟨p :: l', fun k => by simp [replace, hp, h], fun c' => ?_⟩
      by_cases h1 : c' = p.1
      · have : c' ≠ c := fun e => hp (e.symm.trans h1)
        simp [List.lookup, h1, Ne.symm hp]
      · have : (c' == p.1) = false := by simpa using h1
        simp [List.lookup, this, h']

theorem Tree.set_eq (c : Cell) (v : V) (t : Tree V) (ds : List Bool) :
    ∃ t' : Tree V, (∀ {R : Type} (k : Tree V → R), t.set c v ds k = k t') ∧
      ∀ ds' c', (t'.at ds').lookup c' =
        if ds' = ds ∧ c' = c then some v else (t.at ds').lookup c' := by
  induction t generalizing ds with
  | leaf =>
    induction ds with
    | nil =>
      refine ⟨_, fun k => rfl, fun ds' c' => ?_⟩
      rcases ds' with _ | ⟨_ | _, ds'⟩ <;> simp [Tree.at, List.lookup]
      by_cases h : c' = c
      · simp [h]
      · simp [h, beq_eq_false_iff_ne.mpr h]
    | cons d ds ih =>
      obtain ⟨t', h, h'⟩ := ih
      cases d
      · refine ⟨.node .leaf [] t', fun k => by simp [Tree.set, h], fun ds' c' => ?_⟩
        rcases ds' with _ | ⟨_ | _, ds'⟩ <;> simp [Tree.at]
        simpa [Tree.at] using h' ds' c'
      · refine ⟨.node t' [] .leaf, fun k => by simp [Tree.set, h], fun ds' c' => ?_⟩
        rcases ds' with _ | ⟨_ | _, ds'⟩ <;> simp [Tree.at]
        simpa [Tree.at] using h' ds' c'
  | node l here r ihl ihr =>
    rcases ds with _ | ⟨_ | _, ds⟩
    · obtain ⟨l', h, h'⟩ := replace_eq c v here
      refine ⟨.node l l' r, fun k => by simp [Tree.set, h], fun ds' c' => ?_⟩
      rcases ds' with _ | ⟨_ | _, ds'⟩ <;> simp [Tree.at, h']
    · obtain ⟨t', h, h'⟩ := ihr ds
      refine ⟨.node l here t', fun k => by simp [Tree.set, h], fun ds' c' => ?_⟩
      rcases ds' with _ | ⟨_ | _, ds'⟩ <;> simp [Tree.at, h']
    · obtain ⟨t', h, h'⟩ := ihl ds
      refine ⟨.node t' here r, fun k => by simp [Tree.set, h], fun ds' c' => ?_⟩
      rcases ds' with _ | ⟨_ | _, ds'⟩ <;> simp [Tree.at, h']

/-- A tree that holds what a memory holds. -/
def Holds (t : Tree (Option V)) (m : Mem (Option V)) : Prop := ∀ c, t.get c = m c

/-- Memory with one cell changed. -/
def Mem.set (m : Mem V) (c : Cell) (v : V) : Mem V := fun c' => if c' = c then v else m c'

theorem holds_set {t : Tree (Option V)} {m : Mem (Option V)} (h : Holds t m) (c : Cell)
    (v : Option V) : ∃ t' : Tree (Option V),
      (∀ {R : Type} (k : Tree (Option V) → R), t.set c v (key c) k = k t') ∧
      Holds t' (m.set c v) := by
  obtain ⟨t', h₁, h₂⟩ := t.set_eq c v (key c)
  refine ⟨t', h₁, fun c' => ?_⟩
  by_cases hc : c' = c
  · subst hc
    simp [Tree.get, h₂, Mem.set]
  · have := h c'
    simp only [Tree.get] at this
    simp [Tree.get, h₂, Mem.set, hc, this]

/-! ## Running -/

section
variable (I : Interp (Option V)) (now : Now (Option V))

def Expr.run (t : Tree (Option V)) (e : Env) : Expr Access Ix → (Option V → R) → R
  | read a, k => now.run (t.get (a.eval e)) k
  | index i, k => now.run (I.index (i.eval e)) k
  | lit s, k => now.run (I.lit s) k
  | un op a, k => a.run t e fun x => now.run (I.un op x) k
  | bin op a b, k => a.run t e fun x => b.run t e fun y => now.run (I.bin op x y) k
  | tern op a b c, k => a.run t e fun x => b.run t e fun y => c.run t e fun z =>
      now.run (I.tern op x y z) k

/-- `n` rounds of a loop that starts at `i`. -/
def rounds {S : Type} (body : Int → S → (S → R) → R) : Nat → Int → S → (S → R) → R
  | 0, _, s, k => k s
  | n + 1, i, s, k => body i s fun s => Now.int.run (i + 1) fun i => rounds body n i s k

def Code.run : Code → Env → Tree (Option V) → (Tree (Option V) → R) → R
  | skip, _, t, k => k t
  | seq a b, e, t, k => a.run e t fun t => b.run e t k
  | loop _ lo hi body, e, t, k => Now.int.run (lo.eval e) fun lo =>
      Now.nat.run (hi.eval e - lo).toNat fun n =>
        rounds (fun i t k => body.run (e ++ [i]) t k) n lo t k
  | guard c body, e, t, k => match c.eval e with
    | true => body.run e t k
    | false => k t
  | assign s, e, t, k => s.value.run I now t e fun v =>
      now.run (I.store s.write.array v) fun v => t.set (s.write.eval e) v (key (s.write.eval e)) k

variable {I now}

theorem Expr.run_eq {t : Tree (Option V)} {m : Mem (Option V)} (h : Holds t m) (e : Env)
    (v : Expr Access Ix) (k : Option V → R) :
    v.run I now t e k = k ((v.map (·.eval e) (·.eval e)).eval I m) := by
  induction v generalizing k with
  | read a => simp [Expr.run, now.eq, Expr.map, Expr.eval, h (a.eval e)]
  | index | lit => simp [Expr.run, now.eq, Expr.map, Expr.eval]
  | un op a iha => simp [Expr.run, now.eq, Expr.map, Expr.eval, iha]
  | bin op a b iha ihb => simp [Expr.run, now.eq, Expr.map, Expr.eval, iha, ihb]
  | tern op a b c iha ihb ihc => simp [Expr.run, now.eq, Expr.map, Expr.eval, iha, ihb, ihc]

theorem span_succ (lo : Int) (n : Nat) : (List.range (n + 1)).map (fun k => lo + Int.ofNat k) =
    lo :: (List.range n).map fun k => (lo + 1) + Int.ofNat k := by
  rw [List.range_succ_eq_map]
  simp only [List.map_cons, List.map_map]
  congr 1
  · simp
  · refine List.map_congr_left fun k _ => ?_
    simp; omega

theorem Code.run_eq (code : Code) (e : Env) {t : Tree (Option V)} {m : Mem (Option V)}
    (h : Holds t m) : ∃ t' : Tree (Option V),
      (∀ {R : Type} (k : Tree (Option V) → R), code.run I now e t k = k t') ∧
      Holds t' (code.exec I e m) := by
  induction code generalizing e t m with
  | skip => exact ⟨t, fun k => rfl, h⟩
  | seq a b iha ihb =>
    obtain ⟨t₁, r₁, h₁⟩ := iha e h
    obtain ⟨t₂, r₂, h₂⟩ := ihb e h₁
    exact ⟨t₂, fun k => by simp [Code.run, r₁, r₂], h₂⟩
  | guard c body ih =>
    cases hc : c.eval e
    · exact ⟨t, fun k => by simp [Code.run, hc], by simpa [Code.exec, hc] using h⟩
    · obtain ⟨t', r, h'⟩ := ih e h
      exact ⟨t', fun k => by simp [Code.run, hc, r], by simpa [Code.exec, hc] using h'⟩
  | assign s =>
    obtain ⟨t', r, h'⟩ := holds_set h (s.write.eval e)
      (I.store s.write.array ((s.value.map (·.eval e) (·.eval e)).eval I m))
    exact ⟨t', fun k => by simp [Code.run, Expr.run_eq h, now.eq, r], h'⟩
  | loop p lo hi body ih =>
    simp only [Code.run, Code.exec, span, Now.eq]
    generalize (hi.eval e - lo.eval e).toNat = n
    generalize lo.eval e = i
    induction n generalizing i t m with
    | zero => exact ⟨t, fun k => rfl, h⟩
    | succ n ihn =>
      obtain ⟨t₁, r₁, h₁⟩ := ih (e ++ [i]) h
      obtain ⟨t₂, r₂, h₂⟩ := ihn h₁ (i + 1)
      refine ⟨t₂, fun k => by simp [rounds, r₁, Now.eq, r₂], ?_⟩
      rw [span_succ]
      exact h₂
end

/-! ## The memory a run starts with -/

/-- Put values into cells, from the first to the last. -/
def fill (l : List (Cell × V)) (m : Mem V) : Mem V := l.foldl (fun m p => m.set p.1 p.2) m

def Tree.fill (now : Now (Option V)) : List (Cell × Option V) → Tree (Option V) →
    (Tree (Option V) → R) → R
  | [], t, k => k t
  | p :: l, t, k => now.run p.2 fun v => t.set p.1 v (key p.1) fun t => fill now l t k

theorem Tree.fill_eq (now : Now (Option V)) (l : List (Cell × Option V))
    {t : Tree (Option V)} {m : Mem (Option V)} (h : Holds t m) : ∃ t' : Tree (Option V),
      (∀ {R : Type} (k : Tree (Option V) → R), t.fill now l k = k t') ∧
      Holds t' (Loopty.fill l m) := by
  induction l generalizing t m with
  | nil => exact ⟨t, fun k => rfl, h⟩
  | cons p l ih =>
    obtain ⟨t₁, r₁, h₁⟩ := holds_set h p.1 p.2
    obtain ⟨t₂, r₂, h₂⟩ := ih h₁
    exact ⟨t₂, fun k => by simp [Tree.fill, now.eq, r₁, r₂], h₂⟩

/-- Fill an empty memory, run a program, and look at what it leaves. -/
def afterwards (I : Interp (Option V)) (now : Now (Option V)) (code : Code) (e : Env)
    (inputs : List (Cell × Option V)) (test : (Cell → Option V) → Bool) : Bool :=
  Tree.leaf.fill now inputs fun t => code.run I now e t fun t => test t.get

theorem afterwards_eq (I : Interp (Option V)) (now : Now (Option V)) (code : Code) (e : Env)
    (inputs : List (Cell × Option V)) (test : (Cell → Option V) → Bool) :
    afterwards I now code e inputs test =
      test (code.exec I e (fill inputs fun _ => none)) := by
  have h₀ : Holds (.leaf : Tree (Option V)) fun _ => none := fun c => by
    simp [Tree.get, Tree.at]
  obtain ⟨t₁, r₁, h₁⟩ := Tree.fill_eq now inputs h₀
  obtain ⟨t₂, r₂, h₂⟩ := code.run_eq (I := I) (now := now) e h₁
  simp [afterwards, r₁, r₂, funext h₂]

end

end Loopty
