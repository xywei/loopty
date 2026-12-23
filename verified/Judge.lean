import Exact

/-!
From a kernel and its inputs to the two theorems.

`gives` and `givesInAnyOrder` are calculations that Lean's kernel carries out. Where
they say `true`, the statement about the kernel holds.
-/

namespace Loopty

theorem fill_start {V : Type} (make : Int → Int → V) (inputs : List Input) :
    fill ((inputs.flatMap (·.cells make)).map fun p => (p.1, some p.2)) (fun _ => none) =
      start make inputs := by
  rw [fill, start, List.foldl_map]
  rfl

/-! ## The right value -/

noncomputable def gives (k : Kernel) (sizes : Env) (literals : Literals) (inputs : List Input)
    (results : List (Cell × Rat)) : Bool :=
  afterwards (exact literals) Now.rat.option k.code sizes
    ((inputs.flatMap (·.cells scaled)).map fun p => (p.1, some p.2))
    fun m => results.all fun p => decide (m p.1 = some p.2)

theorem gives_sound {k : Kernel} {sizes : Env} {literals : Literals} {inputs : List Input}
    {results : List (Cell × Rat)} (h : gives k sizes literals inputs results = true) :
    k.Gives sizes literals inputs results := by
  rw [gives, afterwards_eq, fill_start] at h
  simpa [Kernel.Gives] using h

/-! ## In any order

The kernel's calculation is not built. Four numbers about it are enough: its value
and its size, counted in steps of its grid, and the bounds on the grids. -/

structure Tally where
  value : Int
  size : Nat
  grid : Int
  low : Int
  high : Int

namespace Tally

def number (n e : Int) : Tally := ⟨n, n.natAbs, e, min e 0, max e 0⟩

def neg (a : Tally) : Tally := { a with value := -a.value }

def add (a b : Tally) : Tally :=
  let g := min a.grid b.grid
  let k := 2 ^ (a.grid - g).toNat
  let k' := 2 ^ (b.grid - g).toNat
  ⟨a.value * (k : Nat) + b.value * (k' : Nat), a.size * k + b.size * k', g,
    min a.low b.low, max a.high b.high⟩

def mul (a b : Tally) : Tally :=
  ⟨a.value * b.value, a.size * b.size, a.grid + b.grid, a.low + b.low, a.high + b.high⟩

def fits (F : Format) (t : Tally) : Bool :=
  decide (t.size < 2 ^ F.digits) && decide (F.low ≤ t.low) && decide (t.high ≤ F.high)

def now : Now Tally where
  run t k := Now.int.run t.value fun v => Now.nat.run t.size fun s =>
    Now.int.run t.grid fun g => Now.int.run t.low fun l => Now.int.run t.high fun h =>
      k ⟨v, s, g, l, h⟩
  eq t k := by simp [Now.eq]

end Tally

def Calc.tally : Calc → Tally
  | number n e => .number n e
  | neg a => a.tally.neg
  | add a b => a.tally.add b.tally
  | mul a b => a.tally.mul b.tally

theorem Calc.tally_eq (c : Calc) : c.tally.grid = c.grid ∧ c.tally.low = c.low ∧
    c.tally.high = c.high ∧ c.value = scaled c.tally.value c.grid ∧
    c.size = scaled c.tally.size c.grid := by
  induction c with
  | number n e => exact ⟨rfl, rfl, rfl, rfl, rfl⟩
  | neg a ih =>
    obtain ⟨g, l, h, v, s⟩ := ih
    refine ⟨g, l, h, ?_, s⟩
    simp [Calc.value, Calc.grid, Calc.tally, Tally.neg, v, scaled, Rat.neg_mul]
  | mul a b iha ihb =>
    obtain ⟨g, l, h, v, s⟩ := iha
    obtain ⟨g', l', h', v', s'⟩ := ihb
    refine ⟨by simp [tally, Tally.mul, grid, g, g'], by simp [tally, Tally.mul, low, l, l'],
      by simp [tally, Tally.mul, high, h, h'], ?_, ?_⟩
    · simp only [value, grid, tally, Tally.mul, v, v', scaled, two_pow_add, Rat.intCast_mul]
      grind
    · simp only [size, grid, tally, Tally.mul, s, s', scaled, two_pow_add, Int.natCast_mul,
        Rat.intCast_mul]
      grind
  | add a b iha ihb =>
    obtain ⟨g, l, h, v, s⟩ := iha
    obtain ⟨g', l', h', v', s'⟩ := ihb
    refine ⟨by simp [tally, Tally.add, grid, g, g'], by simp [tally, Tally.add, low, l, l'],
      by simp [tally, Tally.add, high, h, h'], ?_, ?_⟩
    all_goals
      have ha := two_pow_split (Int.min_le_left a.grid b.grid)
      have hb := two_pow_split (Int.min_le_right a.grid b.grid)
      simp only [value, size, grid, tally, Tally.add, v, v', s, s', g, g', scaled]
      generalize 2 ^ (a.grid - min a.grid b.grid).toNat = k at ha
      generalize 2 ^ (b.grid - min a.grid b.grid).toNat = k' at hb
      simp only [ha, hb, Rat.intCast_mul, Rat.intCast_add, Rat.intCast_natCast,
        Int.natCast_mul, Int.natCast_add]
      grind

theorem Calc.fits_of_tally {F : Format} {c : Calc} (h : c.tally.fits F = true) : c.Fits F := by
  obtain ⟨-, l, u, -, s⟩ := c.tally_eq
  simp only [Tally.fits, Bool.and_eq_true, decide_eq_true_eq] at h
  refine ⟨?_, by omega, by omega⟩
  rw [s, scaled, two_pow_nat]
  exact Rat.mul_lt_mul_of_pos_right (by exact_mod_cast h.1.1) (two_pow_pos _)

/-- The kernel's operations on these numbers. -/
def tallied : Literals → Interp (Option Tally) := ofThree .number .neg .add .mul

/-! A run on tallies is a run on calculations, tallied. -/

theorem Expr.eval_tally (literals : Literals) (m : Mem (Option Calc)) (v : Expr Cell Int) :
    v.eval (tallied literals) (fun c => (m c).map (·.tally)) =
      (v.eval (written literals) m).map (·.tally) := by
  induction v with
  | read | index => rfl
  | lit t => simp only [Expr.eval, tallied, written, ofThree, Option.map_map]; rfl
  | un op a iha =>
    simp only [Expr.eval, iha]
    generalize a.eval (written literals) m = x
    simp only [tallied, written, ofThree]
    split <;> cases x <;> rfl
  | tern => rfl
  | bin op a b iha ihb =>
    simp only [Expr.eval, iha, ihb]
    generalize a.eval (written literals) m = x
    generalize b.eval (written literals) m = y
    simp only [tallied, written, ofThree]
    split
    · rfl
    · cases x <;> cases y <;> simp only [Option.map, Option.bind]
      repeat' split
      all_goals first | rfl | (simp_all; done) | (simp_all; subst_vars; rfl)

theorem Code.exec_tally (literals : Literals) (code : Code) (e : Env) (m : Mem (Option Calc)) :
    code.exec (tallied literals) e (fun c => (m c).map (·.tally)) =
      fun c => (code.exec (written literals) e m c).map (·.tally) := by
  induction code generalizing e m with
  | skip => rfl
  | seq a b iha ihb => simp only [Code.exec, iha, ihb]
  | guard c body ih => simp only [Code.exec]; split <;> simp [ih]
  | assign s =>
    funext c
    simp only [Code.exec, Event.run, Expr.eval_tally]
    split <;> rfl
  | loop p lo hi body ih =>
    simp only [Code.exec]
    generalize span (lo.eval e) (hi.eval e) = l
    induction l generalizing m with
    | nil => rfl
    | cons i l ihl => simp only [List.foldl_cons, ih, ihl]

theorem start_tally (inputs : List Input) : start Tally.number inputs =
    fun c => (start Calc.number inputs c).map (·.tally) := by
  have cells : ∀ a : Input, a.cells Tally.number =
      (a.cells Calc.number).map fun p => (p.1, p.2.tally) := fun a => by
    simp only [Input.cells, List.map_map]; rfl
  have fold : ∀ (l : List (Cell × Calc)) (m : Mem (Option Calc)),
      (l.map fun p => (p.1, p.2.tally)).foldl
        (fun m p c => if c = p.1 then some p.2 else m c) (fun c => (m c).map (·.tally)) =
      fun c => (l.foldl (fun m p c => if c = p.1 then some p.2 else m c) m c).map
        (·.tally) := by
    intro l
    induction l with
    | nil => intro m; rfl
    | cons p l ih =>
      intro m
      simp only [List.map_cons, List.foldl_cons, ← ih]
      congr 1
      funext c
      split <;> rfl
  simp only [start, cells]
  rw [← fold, List.map_flatMap]
  rfl

noncomputable def givesInAnyOrder (F : Format) (k : Kernel) (sizes : Env)
    (literals : Literals) (inputs : List Input) (results : List (Cell × Rat)) : Bool :=
  afterwards (tallied literals) Tally.now.option k.code sizes
    ((inputs.flatMap (·.cells .number)).map fun p => (p.1, some p.2))
    fun m => results.all fun p => match m p.1 with
      | some t => t.fits F && decide (scaled t.value t.grid = p.2)
      | none => false

theorem givesInAnyOrder_sound {F : Format} {k : Kernel} {sizes : Env} {literals : Literals}
    {inputs : List Input} {results : List (Cell × Rat)}
    (h : givesInAnyOrder F k sizes literals inputs results = true) :
    k.GivesInAnyOrder F sizes literals inputs results := by
  rw [givesInAnyOrder, afterwards_eq, fill_start, start_tally, Code.exec_tally,
    List.all_eq_true] at h
  intro p hp
  have := h p hp
  cases hc : k.code.exec (written literals) sizes (start .number inputs) p.1 with
  | none => simp [hc] at this
  | some c =>
    simp only [hc, Option.map_some, Bool.and_eq_true, decide_eq_true_eq] at this
    have value : c.value = p.2 := by rw [← this.2, c.tally_eq.2.2.2.1, c.tally_eq.1]
    exact ⟨c, rfl, value, fun c' hr r hret =>
      (exact_in_any_order (Calc.fits_of_tally this.1) hr hret).trans value⟩

end Loopty
