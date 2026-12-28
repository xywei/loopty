import Standard
import Run
import Exact

/-!
How far rounding can take a result, for every order of the sums.

`enclosed`: a calculation gets a center and a radius, and every run of every reordering
of it returns a number at most the radius away from the center. `sum_within` is the
usual bound for a sum of `n` terms, for every tree of additions.
-/

namespace Loopty

/-! ## What is kept of a calculation

The center, and three things that do not depend on the order: the size of the sum, how
many additions it has, and how large its terms can get. A product has the same three.
A sum that is a term of a larger sum is not closed, so its additions are counted
together with those of the larger one. -/

/-- `reach` bounds the sizes of what the terms return, added up. -/
inductive Shape where
  | zero
  | one
  | leaf (size reach : Rat)
  | sum (size : Rat) (steps : Nat) (reach : Rat)
  | prod (size : Rat) (steps : Nat) (reach : Rat)

/-- `(1 + unit p) ^ n`: how much `n` roundings can enlarge a number. It is written so that
    Lean's kernel computes it with powers of whole numbers. -/
def grown (p n : Nat) : Rat := ((2 ^ p + 1) ^ n : Nat) / ((2 ^ p) ^ n : Nat)

namespace Shape

def size : Shape → Rat
  | zero => 0
  | one => 1
  | leaf s _ | sum s _ _ | prod s _ _ => s

/-- No run returns a number of a larger size. -/
def total (p : Nat) : Shape → Rat
  | zero => 0
  | one => 1
  | leaf _ r => r
  | sum _ n r | prod _ n r => grown p n * r

/-- The shape as a sum: its steps and its reach. -/
def asSum (p : Nat) : Shape → Nat × Rat
  | sum _ n r => (n, r)
  | s => (0, s.total p)

def asProd (p : Nat) : Shape → Nat × Rat
  | prod _ n r => (n, r)
  | s => (0, s.total p)

def isZero : Shape → Bool
  | zero => true
  | _ => false

def isOne : Shape → Bool
  | one => true
  | _ => false

def add (p : Nat) (a b : Shape) : Shape :=
  if a.isZero then b else if b.isZero then a else
    .sum (a.size + b.size) ((a.asSum p).1 + (b.asSum p).1 + 1) ((a.asSum p).2 + (b.asSum p).2)

def mul (p : Nat) (a b : Shape) : Shape :=
  if a.isOne then b else if b.isOne then a else
    .prod (a.size * b.size) ((a.asProd p).1 + (b.asProd p).1 + 1)
      ((a.asProd p).2 * (b.asProd p).2)

theorem isZero_iff {a : Shape} : a.isZero = true ↔ a = zero := by cases a <;> simp [isZero]
theorem isOne_iff {a : Shape} : a.isOne = true ↔ a = one := by cases a <;> simp [isOne]

theorem add_comm (p : Nat) (a b : Shape) : a.add p b = b.add p a := by
  unfold add
  by_cases ha : a.isZero <;> by_cases hb : b.isZero <;> simp only [ha, hb, if_true]
  · rw [isZero_iff.mp ha, isZero_iff.mp hb]
  · simp
  · simp
  · simp only [Bool.false_eq_true, if_false, sum.injEq]
    refine ⟨Rat.add_comm .., by omega, Rat.add_comm ..⟩

theorem mul_comm (p : Nat) (a b : Shape) : a.mul p b = b.mul p a := by
  unfold mul
  by_cases ha : a.isOne <;> by_cases hb : b.isOne <;> simp only [ha, hb, if_true]
  · rw [isOne_iff.mp ha, isOne_iff.mp hb]
  · simp
  · simp
  · simp only [Bool.false_eq_true, if_false, prod.injEq]
    refine ⟨Rat.mul_comm .., by omega, Rat.mul_comm ..⟩

theorem add_assoc (p : Nat) (a b c : Shape) : (a.add p b).add p c = a.add p (b.add p c) := by
  have sum : ∀ s n r, (Shape.sum s n r).isZero = false := fun _ _ _ => rfl
  by_cases ha : a.isZero <;> by_cases hb : b.isZero <;> by_cases hc : c.isZero <;>
    simp [add, ha, hb, hc, sum, asSum, size, Rat.add_assoc] <;> omega

theorem mul_assoc (p : Nat) (a b c : Shape) : (a.mul p b).mul p c = a.mul p (b.mul p c) := by
  have prod : ∀ s n r, (Shape.prod s n r).isOne = false := fun _ _ _ => rfl
  by_cases ha : a.isOne <;> by_cases hb : b.isOne <;> by_cases hc : c.isOne <;>
    simp [mul, ha, hb, hc, prod, asProd, size, Rat.mul_assoc] <;> omega

end Shape

/-- A center with the shape around it. -/
structure Around where
  center : Rat
  shape : Shape

/-- Whether `n * 2 ^ e` has at most `p` digits. -/
def short (p : Nat) (n : Int) : Bool :=
  let k := Nat.log2 n.natAbs + 1 - p
  n.natAbs % 2 ^ k == 0 && decide (n.natAbs / 2 ^ k < 2 ^ p)

/-- The whole part of a square root, by Newton's steps from above. -/
def root (n : Nat) : Nat :=
  let rec go : Nat → Nat → Nat
    | 0, x => x
    | fuel + 1, x => let y := (x + n / x) / 2; if y < x then go fuel y else x
  if n = 0 then 0 else go (Nat.log2 n + 2) (2 ^ (Nat.log2 n / 2 + 1))

namespace Around

variable (p : Nat)

def radius (a : Around) : Rat := a.shape.total p - a.shape.size

/-- A center `v` with the radius `e`. -/
def ofRadius (v e : Rat) : Around := ⟨v, .leaf v.abs (v.abs + e)⟩

def number (n e : Int) : Around :=
  if n = 0 then ⟨0, .zero⟩ else if n = 1 ∧ e = 0 then ⟨1, .one⟩ else
    ofRadius (scaled n e) (if short p n then 0 else unit p * (scaled n e).abs)

def neg (a : Around) : Around := ⟨-a.center, a.shape⟩
def add (a b : Around) : Around := ⟨a.center + b.center, a.shape.add p b.shape⟩
def mul (a b : Around) : Around := ⟨a.center * b.center, a.shape.mul p b.shape⟩

def div (a b : Around) : Option Around :=
  let least := b.center.abs - b.radius p
  if 0 < least then
    let v := a.center / b.center
    let e := (a.radius p * b.center.abs + a.center.abs * b.radius p) / (least * b.center.abs)
    some (ofRadius v (e + unit p * (v.abs + e)))
  else none

/-- `root` finds the ends, and they are checked here, so nothing is proved of it. -/
def sqrt (a : Around) : Option Around :=
  let lo := a.center - a.radius p
  let hi := a.center + a.radius p
  let k : Int := p + 8 - (((Nat.log2 hi.num.natAbs : Int) - Nat.log2 hi.den) / 2)
  let below := scaled (root (lo * scaled 1 (2 * k)).floor.toNat) (-k)
  let above := scaled (root (hi * scaled 1 (2 * k)).floor.toNat + 1) (-k)
  if 0 ≤ lo ∧ 0 ≤ below ∧ 0 ≤ above ∧ below * below ≤ lo ∧ hi ≤ above * above then
    let v := (below + above) / 2
    some (ofRadius v ((above - below) / 2 + unit p * above))
  else none

end Around

def Work.around (p : Nat) : Work → Option Around
  | number n e => some (.number p n e)
  | neg a => (a.around p).map .neg
  | add a b => (a.around p).bind fun a => (b.around p).map fun b => a.add p b
  | mul a b => (a.around p).bind fun a => (b.around p).map fun b => a.mul p b
  | div a b => (a.around p).bind fun a => (b.around p).bind fun b => a.div p b
  | sqrt a => (a.around p).bind fun a => a.sqrt p

/-! ## The order does not matter -/

theorem Around.ext {a b : Around} (h : a.center = b.center) (h' : a.shape = b.shape) : a = b := by
  cases a; cases b; simp_all

theorem Reorders.around {p : Nat} {c c' : Work} (h : Reorders c c') :
    c.around p = c'.around p := by
  have zero : ∀ e, Around.number p 0 e = ⟨0, .zero⟩ := fun e => by simp [Around.number]
  have one : Around.number p 1 0 = ⟨1, .one⟩ := by simp [Around.number]
  induction h with
  | refl => rfl
  | trans _ _ h h' => exact h.trans h'
  | in_neg _ h | in_sqrt _ h => simp only [Work.around, h]
  | in_add _ _ h h' | in_mul _ _ h h' | in_div _ _ h h' => simp only [Work.around, h, h']
  | add_comm a b | mul_comm a b =>
    simp only [Work.around]
    cases a.around p <;> cases b.around p <;>
      simp [Around.add, Around.mul, Shape.add_comm p, Shape.mul_comm p, Rat.add_comm,
        Rat.mul_comm]
    all_goals first | exact Shape.add_comm p _ _ | exact Shape.mul_comm p _ _
  | add_assoc a b c | mul_assoc a b c =>
    simp only [Work.around]
    cases a.around p <;> cases b.around p <;> cases c.around p <;>
      simp [Around.add, Around.mul, Shape.add_assoc, Shape.mul_assoc, Rat.add_assoc,
        Rat.mul_assoc]
  | add_assoc' a b c | mul_assoc' a b c =>
    simp only [Work.around]
    cases a.around p <;> cases b.around p <;> cases c.around p <;>
      simp [Around.add, Around.mul, Shape.add_assoc, Shape.mul_assoc, Rat.add_assoc,
        Rat.mul_assoc]
  | zero a e | zero' a e =>
    simp only [Work.around, zero]
    cases a.around p <;> simp [Around.add, Shape.add_comm p _ .zero]
    all_goals simp [Shape.add, Shape.isZero, Rat.add_zero]
  | one a | one' a =>
    simp only [Work.around, one]
    cases a.around p <;> simp [Around.mul, Shape.mul_comm p _ .one]
    all_goals simp [Shape.mul, Shape.isOne]
  | neg_neg a | neg_neg' a =>
    simp only [Work.around]
    cases a.around p <;> simp [Around.neg, Rat.neg_neg]
  | neg_add a b | neg_add' a b =>
    simp only [Work.around]
    cases a.around p <;> cases b.around p <;> simp [Around.neg, Around.add, Rat.neg_add]
  | neg_mul a b | neg_mul' a b =>
    simp only [Work.around]
    cases a.around p <;> cases b.around p <;> simp [Around.neg, Around.mul, Rat.neg_mul]

/-! ## Sizes -/

theorem abs_le {x y : Rat} : x.abs ≤ y ↔ -y ≤ x ∧ x ≤ y := by
  by_cases h : 0 ≤ x
  · rw [Rat.abs_of_nonneg h]; constructor <;> intro h' <;> grind
  · rw [Rat.abs_of_nonpos (by grind)]; constructor <;> intro h' <;> grind

theorem abs_mul (x y : Rat) : (x * y).abs = x.abs * y.abs := by
  have key : ∀ {x y : Rat}, 0 ≤ x → 0 ≤ y → (x * y).abs = x.abs * y.abs := fun hx hy => by
    rw [Rat.abs_of_nonneg hx, Rat.abs_of_nonneg hy, Rat.abs_of_nonneg (Rat.mul_nonneg hx hy)]
  by_cases hx : 0 ≤ x <;> by_cases hy : 0 ≤ y
  · exact key hx hy
  · have := key hx (y := -y) (by grind)
    rwa [Rat.mul_neg, Rat.abs_neg, Rat.abs_neg] at this
  · have := key (x := -x) (by grind) hy
    rwa [Rat.neg_mul, Rat.abs_neg, Rat.abs_neg] at this
  · have := key (x := -x) (y := -y) (by grind) (by grind)
    rwa [Rat.neg_mul, Rat.mul_neg, Rat.neg_neg, Rat.abs_neg, Rat.abs_neg] at this

theorem abs_add (x y : Rat) : (x + y).abs ≤ x.abs + y.abs := by
  have hx := abs_le.mp (Rat.le_refl (a := x.abs))
  have hy := abs_le.mp (Rat.le_refl (a := y.abs))
  exact abs_le.mpr ⟨by grind, by grind⟩

theorem add_mono {a b c d : Rat} (h : a ≤ b) (h' : c ≤ d) : a + c ≤ b + d := by grind

theorem mul_mono {a b c d : Rat} (ha : 0 ≤ a) (hc : 0 ≤ c) (h : a ≤ b) (h' : c ≤ d) :
    a * c ≤ b * d :=
  Rat.le_trans (Rat.mul_le_mul_of_nonneg_right h hc)
    (Rat.mul_le_mul_of_nonneg_left h' (Rat.le_trans ha h))

theorem div_le {a b c : Rat} (hb : 0 < b) (h : a ≤ c * b) : a / b ≤ c := by
  have := Rat.mul_le_mul_of_nonneg_right h (Rat.le_of_lt (Rat.inv_pos.mpr hb))
  rwa [← Rat.div_def, ← Rat.div_def, Rat.mul_div_cancel (by grind)] at this

theorem unit_pos (p : Nat) : 0 < unit p := by
  rw [unit, Rat.div_def, Rat.one_mul]
  exact Rat.inv_pos.mpr (by exact_mod_cast Nat.two_pow_pos p)

theorem unit_le (p : Nat) : unit p ≤ 1 := by
  have h : (1 : Rat) ≤ ((2 ^ p : Nat) : Rat) := by exact_mod_cast Nat.one_le_two_pow
  rw [unit]
  exact div_le (by grind) (by grind)

theorem grown_eq (p n : Nat) : grown p n = (1 + unit p) ^ n := by
  have h : ((2 ^ p : Nat) : Rat) ≠ 0 := by
    have : 0 < 2 ^ p := Nat.two_pow_pos p
    exact_mod_cast Nat.ne_of_gt this
  have h' : ∀ n, ((2 ^ p : Nat) : Rat) ^ n ≠ 0 := fun n => by
    have : 0 < (2 ^ p) ^ n := Nat.pow_pos (Nat.two_pow_pos p)
    exact_mod_cast Nat.ne_of_gt this
  have e : 1 + unit p = ((2 ^ p + 1 : Nat) : Rat) / (2 ^ p : Nat) := by
    have := Rat.div_mul_cancel (a := 1) h
    have := Rat.div_mul_cancel (a := ((2 ^ p + 1 : Nat) : Rat)) h
    rw [Rat.natCast_add] at *
    unfold unit
    grind
  rw [e, grown, Rat.natCast_pow, Rat.natCast_pow]
  generalize ((2 ^ p + 1 : Nat) : Rat) = a
  generalize ((2 ^ p : Nat) : Rat) = b at h h'
  induction n with
  | zero => simp only [Rat.pow_zero]; decide +kernel
  | succ n ih =>
    rw [Rat.pow_succ (a / b), ← ih, Rat.pow_succ, Rat.pow_succ]
    have h1 := Rat.div_mul_cancel (a := a) h
    have h2 := Rat.div_mul_cancel (a := a ^ n) (h' n)
    have h3 := Rat.mul_div_cancel (a := a ^ n / b ^ n * (a / b)) (b := b ^ n * b) (by
      rw [← Rat.pow_succ]; exact h' (n + 1))
    rw [← h3]
    congr 1
    grind

theorem grown_zero (p : Nat) : grown p 0 = 1 := by simp [grown_eq]
theorem grown_succ (p n : Nat) : grown p (n + 1) = (1 + unit p) * grown p n := by
  rw [grown_eq, grown_eq, Rat.pow_succ, Rat.mul_comm]
theorem grown_add (p n m : Nat) : grown p (n + m) = grown p n * grown p m := by
  induction m with
  | zero => simp [grown_zero]
  | succ m ih => rw [← Nat.add_assoc, grown_succ, grown_succ, ih]; grind

theorem one_le_grown (p n : Nat) : 1 ≤ grown p n := by
  induction n with
  | zero => simp [grown_zero]
  | succ n ih =>
    have := unit_pos p
    have := mul_mono (a := 1) (c := 1) (b := 1 + unit p) (by decide) (by decide) (by grind) ih
    rw [grown_succ]; simpa using this

/-! ## What holds of every center and shape -/

namespace Shape

/-- The size is at most the reach. -/
structure Ok (s : Shape) (p : Nat) : Prop where
  nonneg : 0 ≤ s.size
  sum : s.size ≤ (s.asSum p).2
  prod : s.size ≤ (s.asProd p).2

theorem total_sum (p : Nat) (s : Shape) : s.total p = grown p (s.asSum p).1 * (s.asSum p).2 := by
  cases s <;> simp [total, asSum, grown_zero]

theorem total_prod (p : Nat) (s : Shape) :
    s.total p = grown p (s.asProd p).1 * (s.asProd p).2 := by
  cases s <;> simp [total, asProd, grown_zero]

theorem reach_le {p n : Nat} {r : Rat} (h : 0 ≤ r) : r ≤ grown p n * r := by
  have := Rat.mul_le_mul_of_nonneg_right (one_le_grown p n) h
  simpa using this

theorem Ok.total {s : Shape} {p : Nat} (h : s.Ok p) : s.size ≤ s.total p := by
  rw [total_sum]
  exact Rat.le_trans h.sum (reach_le (Rat.le_trans h.nonneg h.sum))

theorem ok_leaf {p : Nat} {s r : Rat} (h : 0 ≤ s) (h' : s ≤ r) : (leaf s r).Ok p := ⟨h, h', h'⟩

theorem ok_sum {p n : Nat} {s r : Rat} (h : 0 ≤ s) (h' : s ≤ r) : (Shape.sum s n r).Ok p :=
  ⟨h, h', Rat.le_trans h' (reach_le (Rat.le_trans h h'))⟩

theorem ok_prod {p n : Nat} {s r : Rat} (h : 0 ≤ s) (h' : s ≤ r) : (Shape.prod s n r).Ok p :=
  ⟨h, Rat.le_trans h' (reach_le (Rat.le_trans h h')), h'⟩

theorem Ok.add {a b : Shape} {p : Nat} (ha : a.Ok p) (hb : b.Ok p) : (a.add p b).Ok p := by
  unfold Shape.add
  split
  · exact hb
  · split
    · exact ha
    · exact ok_sum (Rat.add_nonneg ha.nonneg hb.nonneg) (add_mono ha.sum hb.sum)

theorem Ok.mul {a b : Shape} {p : Nat} (ha : a.Ok p) (hb : b.Ok p) : (a.mul p b).Ok p := by
  unfold Shape.mul
  split
  · exact hb
  · split
    · exact ha
    · exact ok_prod (Rat.mul_nonneg ha.nonneg hb.nonneg)
        (mul_mono ha.nonneg hb.nonneg ha.prod hb.prod)

/-- One more rounding fits into the total of a sum. -/
theorem total_add {a b : Shape} {p : Nat} (ha : a.Ok p) (hb : b.Ok p)
    (ha0 : a.isZero = false) (hb0 : b.isZero = false) :
    (a.add p b).size = a.size + b.size ∧
      (1 + unit p) * (a.total p + b.total p) ≤ (a.add p b).total p := by
  rw [total_sum p a, total_sum p b]
  simp only [Shape.add, ha0, hb0, Bool.false_eq_true, if_false, size, total, true_and]
  rw [grown_succ, grown_add]
  have hra := Rat.le_trans ha.nonneg ha.sum
  have hrb := Rat.le_trans hb.nonneg hb.sum
  generalize (a.asSum p).2 = ra at *
  generalize (b.asSum p).2 = rb at *
  have h1 := one_le_grown p (a.asSum p).1
  have h2 := one_le_grown p (b.asSum p).1
  generalize grown p (a.asSum p).1 = ga at *
  generalize grown p (b.asSum p).1 = gb at *
  rw [Rat.mul_assoc]
  apply Rat.mul_le_mul_of_nonneg_left _ (by have := unit_pos p; grind)
  have h3 := Rat.mul_nonneg (Rat.mul_nonneg (show 0 ≤ ga by grind) hra) (show 0 ≤ gb - 1 by grind)
  have h4 := Rat.mul_nonneg (Rat.mul_nonneg (show 0 ≤ gb by grind) hrb) (show 0 ≤ ga - 1 by grind)
  grind

theorem total_mul {a b : Shape} {p : Nat} (ha0 : a.isOne = false) (hb0 : b.isOne = false) :
    (a.mul p b).size = a.size * b.size ∧
      (a.mul p b).total p = (1 + unit p) * (a.total p * b.total p) := by
  rw [total_prod p a, total_prod p b]
  simp only [Shape.mul, ha0, hb0, Bool.false_eq_true, if_false, size, total, true_and]
  rw [grown_succ, grown_add]
  grind

end Shape

namespace Around

structure Ok (a : Around) (p : Nat) : Prop where
  shape : a.shape.Ok p
  center : a.center.abs ≤ a.shape.size
  one : a.shape = .one → a.center = 1 ∨ a.center = -1

/-- A run of what `a` stands for may return `r`. -/
structure Near (a : Around) (p : Nat) (r : Rat) : Prop where
  holds : Representable p r
  near : (r - a.center).abs ≤ a.radius p

theorem Ok.radius {a : Around} {p : Nat} (h : a.Ok p) : 0 ≤ a.radius p := by
  have := h.shape.total
  unfold Around.radius; grind

theorem ofRadius_radius (p : Nat) (v e : Rat) : (ofRadius v e).radius p = e := by
  simp only [ofRadius, Around.radius, Shape.total, Shape.size]; grind

theorem ok_ofRadius {p : Nat} {v e : Rat} (h : 0 ≤ e) : (ofRadius v e).Ok p :=
  ⟨Shape.ok_leaf Rat.abs_nonneg (by grind), Rat.le_refl, by simp [ofRadius]⟩

/-- The rounding of a number near the center. -/
theorem rounded {p : Nat} {v s t x r : Rat} (hv : v.abs ≤ s) (hx : (x - v).abs ≤ t - s)
    (h : Rounded p x r) : (r - v).abs ≤ (1 + unit p) * t - s := by
  have h1 : x.abs ≤ t := by
    have := abs_add (x - v) v
    rw [Rat.sub_add_cancel] at this; grind
  have h2 := h.near
  have h3 := Rat.mul_le_mul_of_nonneg_left h1 (Rat.le_of_lt (unit_pos p))
  have h4 := abs_add (r - x) (x - v)
  have h5 : r - x + (x - v) = r - v := by grind
  rw [h5] at h4; grind

theorem Near.zero {a : Around} {p : Nat} {r : Rat} (ha : a.Ok p) (h : a.Near p r)
    (h0 : a.shape.isZero = true) : a.center = 0 ∧ r = 0 := by
  have h1 := ha.center
  have h2 := h.near
  simp only [Around.radius, Shape.isZero_iff.mp h0, Shape.size, Shape.total] at h1 h2
  have h1 := abs_le.mp h1
  have h2 := abs_le.mp h2
  constructor <;> grind

theorem Near.one {a : Around} {p : Nat} {r : Rat} (ha : a.Ok p) (h : a.Near p r)
    (h1 : a.shape.isOne = true) : r = a.center ∧ (r = 1 ∨ r = -1) := by
  have h1 := Shape.isOne_iff.mp h1
  have h2 := h.near
  simp only [Around.radius, h1, Shape.size, Shape.total] at h2
  have h2 := abs_le.mp h2
  have h3 : r = a.center := by grind
  exact ⟨h3, h3 ▸ ha.one h1⟩

theorem Ok.neg {a : Around} {p : Nat} (h : a.Ok p) : a.neg.Ok p :=
  ⟨h.shape, by simpa [Around.neg] using h.center, fun h1 => by
    have := h.one h1
    simp only [Around.neg]; grind⟩

theorem Ok.add {a b : Around} {p : Nat} (ha : a.Ok p) (hb : b.Ok p) : (a.add p b).Ok p := by
  refine ⟨ha.shape.add hb.shape, ?_, ?_⟩
  · simp only [Around.add]
    by_cases ha0 : a.shape.isZero
    · have h := ha.center
      rw [Shape.isZero_iff.mp ha0] at h
      have h := abs_le.mp h
      have : a.center = 0 := by simp only [Shape.size] at h; grind
      simpa [Shape.add, ha0, this, Rat.zero_add] using hb.center
    · by_cases hb0 : b.shape.isZero
      · have h := hb.center
        rw [Shape.isZero_iff.mp hb0] at h
        have h := abs_le.mp h
        have : b.center = 0 := by simp only [Shape.size] at h; grind
        simpa [Shape.add, ha0, hb0, this, Rat.add_zero] using ha.center
      · rw [(Shape.total_add ha.shape hb.shape (by simpa using ha0) (by simpa using hb0)).1]
        exact Rat.le_trans (abs_add ..) (add_mono ha.center hb.center)
  · intro h
    simp only [Around.add, Shape.add] at h ⊢
    split at h
    · rename_i h0
      have h1 := ha.center
      rw [Shape.isZero_iff.mp h0] at h1
      have h1 := abs_le.mp h1
      have := hb.one h
      simp only [Shape.size] at h1; grind
    · split at h
      · rename_i h0
        have h1 := hb.center
        rw [Shape.isZero_iff.mp h0] at h1
        have h1 := abs_le.mp h1
        have := ha.one h
        simp only [Shape.size] at h1; grind
      · cases h

theorem Ok.mul {a b : Around} {p : Nat} (ha : a.Ok p) (hb : b.Ok p) : (a.mul p b).Ok p := by
  refine ⟨ha.shape.mul hb.shape, ?_, ?_⟩
  · simp only [Around.mul]
    rw [abs_mul]
    by_cases ha1 : a.shape.isOne
    · have h : a.center.abs = 1 := by
        rcases ha.one (Shape.isOne_iff.mp ha1) with h | h <;> rw [h] <;> decide
      simpa [Shape.mul, ha1, h, Rat.one_mul] using hb.center
    · by_cases hb1 : b.shape.isOne
      · have h : b.center.abs = 1 := by
          rcases hb.one (Shape.isOne_iff.mp hb1) with h | h <;> rw [h] <;> decide
        simpa [Shape.mul, ha1, hb1, h, Rat.mul_one] using ha.center
      · rw [(Shape.total_mul (by simpa using ha1) (by simpa using hb1)).1]
        exact mul_mono Rat.abs_nonneg Rat.abs_nonneg ha.center hb.center
  · intro h
    simp only [Around.mul, Shape.mul] at h ⊢
    split at h
    · rename_i h1
      have := ha.one (Shape.isOne_iff.mp h1)
      have := hb.one h
      grind
    · split at h
      · rename_i h1
        have := hb.one (Shape.isOne_iff.mp h1)
        have := ha.one h
        grind
      · cases h

/-! ## Each step -/

theorem representable_neg {p : Nat} {x : Rat} (h : Representable p x) : Representable p (-x) := by
  obtain ⟨n, e, h, h'⟩ := h
  exact ⟨-n, e, by rw [h]; simp [scaled, Rat.neg_mul], by simpa using h'⟩

theorem Near.neg {a : Around} {p : Nat} {r : Rat} (h : a.Near p r) : a.neg.Near p (-r) := by
  refine ⟨representable_neg h.holds, ?_⟩
  have h1 := h.near
  have : -r - a.neg.center = -(r - a.center) := by simp only [Around.neg]; grind
  rw [this, Rat.abs_neg]
  exact h1

/-- The exact product of two results. -/
theorem product_near {v w s s' t t' x y : Rat} (hv : v.abs ≤ s) (hw : w.abs ≤ s')
    (hx : (x - v).abs ≤ t - s) (hy : (y - w).abs ≤ t' - s') :
    (x * y - v * w).abs ≤ t * t' - s * s' := by
  have e : x * y - v * w = (x - v) * (y - w) + (v * (y - w) + (x - v) * w) := by grind
  have h1 := abs_add ((x - v) * (y - w)) (v * (y - w) + (x - v) * w)
  have h2 := abs_add (v * (y - w)) ((x - v) * w)
  rw [← e] at h1
  simp only [abs_mul] at h1 h2
  have h3 := mul_mono Rat.abs_nonneg Rat.abs_nonneg hx hy
  have h4 := mul_mono Rat.abs_nonneg Rat.abs_nonneg hv hy
  have h5 := mul_mono Rat.abs_nonneg Rat.abs_nonneg hx hw
  grind

/-- A step that adds two numbers near their centers. One of them may be a product
    that was not rounded. -/
theorem sum_near {a b : Around} {p : Nat} {x y r : Rat} (ha : a.Ok p) (hb : b.Ok p)
    (ha0 : a.shape.isZero = false) (hb0 : b.shape.isZero = false)
    (hx : (x - a.center).abs ≤ a.radius p) (hy : (y - b.center).abs ≤ b.radius p)
    (h : Rounded p (x + y) r) : (a.add p b).Near p r := by
  refine ⟨h.holds, ?_⟩
  obtain ⟨h1, h2⟩ := Shape.total_add ha.shape hb.shape ha0 hb0
  have h3 : (a.center + b.center).abs ≤ a.shape.size + b.shape.size :=
    Rat.le_trans (abs_add ..) (add_mono ha.center hb.center)
  have h4 : (x + y - (a.center + b.center)).abs ≤
      (a.shape.total p + b.shape.total p) - (a.shape.size + b.shape.size) := by
    have e : x + y - (a.center + b.center) = (x - a.center) + (y - b.center) := by grind
    have := abs_add (x - a.center) (y - b.center)
    rw [e]
    simp only [Around.radius] at hx hy
    grind
  have h5 := rounded h3 h4 h
  simp only [Around.radius, Around.add, h1]
  grind

theorem Near.add {a b : Around} {p : Nat} {x y r : Rat} (ha : a.Ok p) (hb : b.Ok p)
    (hx : a.Near p x) (hy : b.Near p y) (h : Rounded p (x + y) r) : (a.add p b).Near p r := by
  by_cases ha0 : a.shape.isZero
  · obtain ⟨h1, rfl⟩ := hx.zero ha ha0
    have e : a.add p b = b :=
      Around.ext (by simp [Around.add, h1, Rat.zero_add])
        (by simp [Around.add, Shape.add, ha0])
    rw [Rat.zero_add] at h
    rw [e, h.keeps hy.holds]; exact hy
  · by_cases hb0 : b.shape.isZero
    · obtain ⟨h1, rfl⟩ := hy.zero hb hb0
      have e : a.add p b = a :=
        Around.ext (by simp [Around.add, h1, Rat.add_zero])
          (by simp [Around.add, Shape.add, ha0, hb0])
      rw [Rat.add_zero] at h
      rw [e, h.keeps hx.holds]; exact hx
    · exact sum_near ha hb (by simpa using ha0) (by simpa using hb0) hx.near hy.near h

/-- A product before its rounding. Where a factor is one, there is no rounding. -/
theorem unrounded {a b : Around} {p : Nat} {x y : Rat} (ha : a.Ok p) (hb : b.Ok p)
    (hx : a.Near p x) (hy : b.Near p y) :
    (x * y - (a.mul p b).center).abs ≤ (a.mul p b).radius p ∧
      ∀ r, Rounded p (x * y) r → (a.mul p b).Near p r := by
  by_cases ha1 : a.shape.isOne
  · obtain ⟨h1, h2⟩ := hx.one ha ha1
    have near : (a.mul p b).Near p (x * y) := by
      have s : (a.mul p b).shape = b.shape := by simp [Around.mul, Shape.mul, ha1]
      constructor
      · rcases h2 with h2 | h2 <;> rw [h2]
        · simpa using hy.holds
        · simpa [Rat.neg_mul] using representable_neg hy.holds
      · have : x * y - (a.mul p b).center = x * (y - b.center) := by
          simp only [Around.mul, ← h1]; grind
        have hx1 : x.abs = 1 := by rcases h2 with h2 | h2 <;> rw [h2] <;> decide
        rw [this, abs_mul, hx1, Rat.one_mul]
        simpa only [Around.radius, s] using hy.near
    exact ⟨near.near, fun r h => h.keeps near.holds ▸ near⟩
  · by_cases hb1 : b.shape.isOne
    · obtain ⟨h1, h2⟩ := hy.one hb hb1
      have near : (a.mul p b).Near p (x * y) := by
        have s : (a.mul p b).shape = a.shape := by simp [Around.mul, Shape.mul, ha1, hb1]
        constructor
        · rcases h2 with h2 | h2 <;> rw [h2]
          · simpa using hx.holds
          · simpa [Rat.mul_neg] using representable_neg hx.holds
        · have : x * y - (a.mul p b).center = (x - a.center) * y := by
            simp only [Around.mul, ← h1]; grind
          have hy1 : y.abs = 1 := by rcases h2 with h2 | h2 <;> rw [h2] <;> decide
          rw [this, abs_mul, hy1, Rat.mul_one]
          simpa only [Around.radius, s] using hx.near
      exact ⟨near.near, fun r h => h.keeps near.holds ▸ near⟩
    · obtain ⟨h1, h2⟩ := Shape.total_mul (p := p) (a := a.shape) (b := b.shape)
        (by simpa using ha1) (by simpa using hb1)
      have h3 := product_near ha.center hb.center hx.near hy.near
      have h4 : (a.center * b.center).abs ≤ a.shape.size * b.shape.size := by
        rw [abs_mul]; exact mul_mono Rat.abs_nonneg Rat.abs_nonneg ha.center hb.center
      have h5 := Rat.mul_nonneg (Rat.le_trans ha.shape.nonneg ha.shape.total)
        (Rat.le_trans hb.shape.nonneg hb.shape.total)
      have h6 := Rat.mul_nonneg (Rat.le_of_lt (unit_pos p)) h5
      simp only [Around.radius, Around.mul, h1, h2]
      exact ⟨by grind, fun r h => ⟨h.holds, by
        simp only [Around.radius, h1, h2]; exact rounded h4 h3 h⟩⟩

theorem Near.fused {a b c : Around} {p : Nat} {x y z r : Rat} (ha : a.Ok p) (hb : b.Ok p)
    (hc : c.Ok p) (hx : a.Near p x) (hy : b.Near p y) (hz : c.Near p z)
    (h : Rounded p (x * y + z) r) : ((a.mul p b).add p c).Near p r := by
  obtain ⟨h1, h2⟩ := unrounded ha hb hx hy
  have hab := ha.mul hb
  by_cases hc0 : c.shape.isZero
  · obtain ⟨h3, rfl⟩ := hz.zero hc hc0
    rw [Rat.add_zero] at h
    have hr := h2 r h
    exact hr.add hab hc hz (by rw [Rat.add_zero]; exact ⟨by
      rw [Rat.sub_self]; simpa using Rat.mul_nonneg (Rat.le_of_lt (unit_pos p)) Rat.abs_nonneg,
      hr.holds, fun _ => rfl⟩)
  · by_cases h0 : (a.mul p b).shape.isZero
    · have hv := hab.center
      simp only [Around.radius, Shape.isZero_iff.mp h0, Shape.size, Shape.total] at h1 hv
      have h1 := abs_le.mp h1
      have hv := abs_le.mp hv
      have e : x * y = 0 := by grind
      rw [e, Rat.zero_add] at h
      have e' : (a.mul p b).add p c = c :=
        Around.ext (by simp only [Around.add]; grind) (by simp [Around.add, Shape.add, h0])
      rw [e', h.keeps hz.holds]; exact hz
    · exact sum_near hab hc (by simpa using h0) (by simpa using hc0) h1 hz.near h

theorem le_of_sq {a b : Rat} (hb : 0 ≤ b) (h : a * a ≤ b * b) : a ≤ b := by
  false_or_by_contra
  rename_i h'
  have h' : b < a := by grind
  have h1 := Rat.mul_le_mul_of_nonneg_left (Rat.le_of_lt h') hb
  have h2 := Rat.mul_lt_mul_of_pos_right h' (show 0 < a by grind)
  grind

theorem Near.div {a b q : Around} {p : Nat} {x y r : Rat} (hx : a.Near p x) (hy : b.Near p y)
    (ha : a.Ok p) (hb : b.Ok p) (h0 : y ≠ 0) (hq : a.div p b = some q)
    (h : Rounded p (x / y) r) : q.Ok p ∧ q.Near p r := by
  simp only [Around.div] at hq
  split at hq
  · rename_i hl
    obtain rfl := Option.some.inj hq
    have hra := ha.radius
    have hrb := hb.radius
    have hu := unit_pos p
    have hx := hx.near
    have hy := hy.near
    generalize a.radius p = ea at *
    generalize b.radius p = eb at *
    generalize a.center = v at *
    generalize b.center = w at *
    have hw : 0 < w.abs := by grind
    have hw0 : w ≠ 0 := Rat.abs_pos_iff.mp hw
    have hy1 : w.abs - eb ≤ y.abs := by
      have h1 := abs_add (w - y) y
      rw [Rat.sub_add_cancel, Rat.abs_sub_comm] at h1; grind
    have hd := Rat.mul_pos hl hw
    have he0 : 0 ≤ (ea * w.abs + v.abs * eb) / ((w.abs - eb) * w.abs) := by
      rw [Rat.div_def]
      exact Rat.mul_nonneg (Rat.add_nonneg (Rat.mul_nonneg hra Rat.abs_nonneg)
        (Rat.mul_nonneg Rat.abs_nonneg hrb)) (Rat.le_of_lt (Rat.inv_pos.mpr hd))
    have hd' := Rat.div_mul_cancel (a := ea * w.abs + v.abs * eb)
      (b := (w.abs - eb) * w.abs) (by grind)
    have key : (x / y - v / w).abs ≤
        (ea * w.abs + v.abs * eb) / ((w.abs - eb) * w.abs) := by
      have e1 : (x / y - v / w) * (y * w) = (x - v) * w + v * (w - y) := by
        have := Rat.div_mul_cancel (a := x) h0
        have := Rat.div_mul_cancel (a := v) hw0
        grind
      have e2 : ((x / y - v / w) * (y * w)).abs ≤ ea * w.abs + v.abs * eb := by
        rw [e1]
        refine Rat.le_trans (abs_add ..) (add_mono ?_ ?_)
        · rw [abs_mul]; exact Rat.mul_le_mul_of_nonneg_right hx Rat.abs_nonneg
        · rw [abs_mul, Rat.abs_sub_comm (x := w)]
          exact Rat.mul_le_mul_of_nonneg_left hy Rat.abs_nonneg
      rw [abs_mul, abs_mul] at e2
      false_or_by_contra
      rename_i hn
      have hn : (ea * w.abs + v.abs * eb) / ((w.abs - eb) * w.abs) < (x / y - v / w).abs := by
        grind
      have h1 := Rat.mul_lt_mul_of_pos_right hn hd
      have h2 := Rat.mul_le_mul_of_nonneg_left
        (Rat.mul_le_mul_of_nonneg_right hy1 (Rat.abs_nonneg (x := w)))
        (Rat.abs_nonneg (x := x / y - v / w))
      grind
    generalize (ea * w.abs + v.abs * eb) / ((w.abs - eb) * w.abs) = e at *
    have hv : 0 ≤ (v / w).abs := Rat.abs_nonneg
    have h1 := Rat.mul_nonneg (Rat.le_of_lt hu) (Rat.add_nonneg hv he0)
    refine ⟨ok_ofRadius (by grind), h.holds, ?_⟩
    rw [ofRadius_radius]
    have := rounded (s := (v / w).abs) (t := (v / w).abs + e) Rat.le_refl (by grind) h
    simp only [ofRadius]
    grind
  · cases hq

theorem Near.sqrt {a q : Around} {p : Nat} {x r : Rat} (hx : a.Near p x)
    (hq : a.sqrt p = some q) (h : RoundedRoot p x r) : q.Ok p ∧ q.Near p r := by
  simp only [Around.sqrt] at hq
  split at hq
  · rename_i hc
    obtain rfl := Option.some.inj hq
    generalize scaled _ _ = l at hc
    generalize scaled _ _ = u at hc
    obtain ⟨hlo, hl, hu, hl2, hu2⟩ := hc
    have hx := abs_le.mp hx.near
    have hd := unit_pos p
    have hd1 := unit_le p
    have low : (1 - unit p) * l ≤ r := by
      apply le_of_sq h.nonneg
      refine Rat.le_trans ?_ h.low
      have := Rat.mul_le_mul_of_nonneg_left (show l * l ≤ x by grind)
        (Rat.mul_nonneg (show 0 ≤ 1 - unit p by grind) (show 0 ≤ 1 - unit p by grind))
      grind
    have high : r ≤ (1 + unit p) * u := by
      apply le_of_sq (Rat.mul_nonneg (by grind) hu)
      refine Rat.le_trans h.high ?_
      have := Rat.mul_le_mul_of_nonneg_left (show x ≤ u * u by grind)
        (Rat.mul_nonneg (show 0 ≤ 1 + unit p by grind) (show 0 ≤ 1 + unit p by grind))
      grind
    have hlu : l ≤ u := le_of_sq hu (by grind)
    have h1 := Rat.mul_le_mul_of_nonneg_left hlu (Rat.le_of_lt hd)
    have h2 := Rat.mul_nonneg (Rat.le_of_lt hd) hu
    refine ⟨ok_ofRadius (by grind), h.holds, ?_⟩
    rw [ofRadius_radius]
    exact abs_le.mpr ⟨by simp only [ofRadius]; grind, by simp only [ofRadius]; grind⟩
  · cases hq

theorem short_sound {p : Nat} {n : Int} (e : Int) (h : short p n = true) :
    Representable p (scaled n e) := by
  simp only [short, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at h
  generalize Nat.log2 n.natAbs + 1 - p = k at h
  have h1 := Nat.div_add_mod n.natAbs (2 ^ k)
  rw [h.1, Nat.add_zero] at h1
  refine ⟨n.sign * (n.natAbs / 2 ^ k : Nat), k + e, ?_, ?_⟩
  · have h2 : n = n.sign * (n.natAbs / 2 ^ k : Nat) * (2 ^ k : Nat) := by
      rw [Int.mul_assoc, ← Int.natCast_mul, Nat.mul_comm, h1, Int.sign_mul_natAbs]
    conv => lhs; rw [h2]
    rw [scaled, scaled, two_pow_add, two_pow_nat, Rat.intCast_mul, Rat.intCast_natCast]
    grind
  · refine Nat.lt_of_le_of_lt ?_ h.2
    rw [Int.natAbs_mul, Int.natAbs_natCast, Int.natAbs_sign]
    split <;> simp

theorem ok_number (p : Nat) (n e : Int) : (Around.number p n e).Ok p := by
  have hu := unit_pos p
  unfold Around.number
  split
  · exact ⟨⟨by simp [Shape.size], by simp [Shape.size, Shape.asSum, Shape.total],
      by simp [Shape.size, Shape.asProd, Shape.total]⟩, by simp [Shape.size], by simp⟩
  · split
    · exact ⟨⟨by simp only [Shape.size]; decide +kernel, by simp [Shape.size, Shape.asSum, Shape.total],
        by simp [Shape.size, Shape.asProd, Shape.total]⟩, by simp only [Shape.size]; decide +kernel,
        by simp⟩
    · apply ok_ofRadius
      split
      · exact Rat.le_refl
      · exact Rat.mul_nonneg (Rat.le_of_lt hu) Rat.abs_nonneg

theorem Near.number {p : Nat} (hp : 0 < p) {n e : Int} {r : Rat}
    (h : Rounded p (scaled n e) r) :
    (Around.number p n e).Near p r := by
  refine ⟨h.holds, ?_⟩
  have hn := h.near
  unfold Around.number
  split
  · rename_i h0
    subst h0
    simp only [scaled, Rat.intCast_zero, Rat.zero_mul, Rat.abs_zero, Rat.mul_zero] at hn
    simp only [Around.radius, Shape.total, Shape.size]
    grind
  · split
    · rename_i h1
      obtain ⟨rfl, rfl⟩ := h1
      have h1 : (scaled 1 0) = 1 := by decide +kernel
      rw [h1] at h
      have : Representable p 1 := 
        ⟨1, 0, h1.symm, by simpa using Nat.one_lt_two_pow (by omega : p ≠ 0)⟩
      simp only [h.keeps this, Around.radius, Shape.total, Shape.size]
      decide +kernel
    · rw [ofRadius_radius]
      split
      · rename_i hs
        rw [h.keeps (short_sound e hs)]
        simp only [ofRadius, Rat.sub_self]
        exact Rat.le_refl
      · exact hn

end Around

/-! ## The bound -/

theorem Runs.near {p : Nat} (hp : 0 < p) {c : Work} {r : Rat} (h : Runs p c r) :
    ∀ {a : Around}, c.around p = some a → a.Ok p ∧ a.Near p r := by
  induction h with
  | number h =>
    intro a ha
    obtain rfl := Option.some.inj ha
    exact ⟨Around.ok_number .., .number hp h⟩
  | neg _ ih =>
    intro a ha
    obtain ⟨b, hb, rfl⟩ := Option.map_eq_some_iff.mp ha
    exact ⟨(ih hb).1.neg, (ih hb).2.neg⟩
  | add _ _ h iha ihb =>
    intro q hq
    obtain ⟨a, ha, hq⟩ := Option.bind_eq_some_iff.mp hq
    obtain ⟨b, hb, rfl⟩ := Option.map_eq_some_iff.mp hq
    have ha := iha ha
    have hb := ihb hb
    exact ⟨ha.1.add hb.1, ha.2.add ha.1 hb.1 hb.2 h⟩
  | mul _ _ h iha ihb =>
    intro q hq
    obtain ⟨a, ha, hq⟩ := Option.bind_eq_some_iff.mp hq
    obtain ⟨b, hb, rfl⟩ := Option.map_eq_some_iff.mp hq
    have ha := iha ha
    have hb := ihb hb
    exact ⟨ha.1.mul hb.1, (Around.unrounded ha.1 hb.1 ha.2 hb.2).2 _ h⟩
  | fused _ _ _ h iha ihb ihc =>
    intro q hq
    obtain ⟨ab, hab, hq⟩ := Option.bind_eq_some_iff.mp hq
    obtain ⟨c, hc, rfl⟩ := Option.map_eq_some_iff.mp hq
    obtain ⟨a, ha, hab⟩ := Option.bind_eq_some_iff.mp hab
    obtain ⟨b, hb, rfl⟩ := Option.map_eq_some_iff.mp hab
    have ha := iha ha
    have hb := ihb hb
    have hc := ihc hc
    exact ⟨(ha.1.mul hb.1).add hc.1, .fused ha.1 hb.1 hc.1 ha.2 hb.2 hc.2 h⟩
  | div _ _ h0 h iha ihb =>
    intro q hq
    obtain ⟨a, ha, hq⟩ := Option.bind_eq_some_iff.mp hq
    obtain ⟨b, hb, hq⟩ := Option.bind_eq_some_iff.mp hq
    have ha := iha ha
    have hb := ihb hb
    exact ha.2.div hb.2 ha.1 hb.1 h0 hq h
  | sqrt _ _ h iha =>
    intro q hq
    obtain ⟨a, ha, hq⟩ := Option.bind_eq_some_iff.mp hq
    exact (iha ha).2.sqrt hq h

/-- **The theorem.** Whatever order the compiler chooses, a run returns a number near the
    center. -/
theorem enclosed {p : Nat} (hp : 0 < p) {c c' : Work} {a : Around} {r : Rat}
    (h : c.around p = some a) (hc : Reorders c c') (hr : Runs p c' r) :
    a.center - a.radius p ≤ r ∧ r ≤ a.center + a.radius p := by
  have := abs_le.mp (hr.near hp (hc.around ▸ h)).2.near
  constructor <;> grind

/-! ## Sums -/

/-- `Adds terms c`: the calculation `c` adds the terms, each of them once, in some order
    and some grouping. Any part of the sum may start from a zero. -/
inductive Adds : List Work → Work → Prop
  | term (t) : Adds [t] t
  | zero (e) : Adds [] (.number 0 e)
  | add {s t a b} : Adds s a → Adds t b → Adds (s ++ t) (.add a b)
  | perm {s t a} : s.Perm t → Adds s a → Adds t a

/-- What is known of one term: it has the value `v` and the size `s`, no run returns more
    than `m`, and it is not a sum itself. -/
structure Term (p : Nat) (t : Work) (v s m : Rat) : Prop where
  around : ∃ a, t.around p = some a ∧ a.Ok p ∧ a.center = v ∧ a.shape.size = s ∧
    a.shape.total p ≤ m ∧ (a.shape.asSum p).1 = 0

theorem sum_nonneg {l : List Rat} (h : ∀ x ∈ l, 0 ≤ x) : 0 ≤ l.sum := by
  induction l with
  | nil => exact Rat.le_refl
  | cons x l ih =>
    rw [List.sum_cons]
    exact Rat.add_nonneg (h x (by simp)) (ih fun y hy => h y (by simp [hy]))

theorem Adds.around {p : Nat} {v s m : Work → Rat} {ts : List Work} {c : Work}
    (h : Adds ts c) (ht : ∀ t ∈ ts, Term p t (v t) (s t) (m t)) :
    ∃ a, c.around p = some a ∧ a.Ok p ∧ a.center = (ts.map v).sum ∧
      a.shape.size = (ts.map s).sum ∧ (a.shape.asSum p).1 ≤ ts.length - 1 ∧
      (a.shape.isZero = false → 0 < ts.length) ∧ (a.shape.asSum p).2 ≤ (ts.map m).sum := by
  induction h with
  | term t =>
    obtain ⟨a, h, hok, hv, hs, hm, h0⟩ := (ht t (by simp)).around
    rw [Shape.total_sum, h0, grown_zero, Rat.one_mul] at hm
    exact ⟨a, h, hok, by simpa [Rat.add_zero], by simpa [Rat.add_zero], by omega, by simp,
      by simpa [Rat.add_zero]⟩
  | zero e =>
    exact ⟨_, rfl, Around.ok_number .., by simp [Around.number], by
      simp [Around.number, Shape.size], by simp [Around.number, Shape.asSum],
      by simp [Around.number, Shape.isZero], by
      simp [Around.number, Shape.asSum, Shape.total]⟩
  | perm hp _ ih =>
    obtain ⟨a, h, hok, hv, hs, hn, h0, hm⟩ := ih fun t h => ht t (hp.mem_iff.mp h)
    exact ⟨a, h, hok, hv.trans (sum_perm (hp.map v)), hs.trans (sum_perm (hp.map s)),
      hp.length_eq ▸ hn, hp.length_eq ▸ h0, sum_perm (hp.map m) ▸ hm⟩
  | @add l l' a b _ _ iha ihb =>
    have hta : ∀ t ∈ l, Term p t (v t) (s t) (m t) := fun t h => ht t (by simp [h])
    have htb : ∀ t ∈ l', Term p t (v t) (s t) (m t) := fun t h => ht t (by simp [h])
    have pos : ∀ l : List Work, (∀ t ∈ l, Term p t (v t) (s t) (m t)) → 0 ≤ (l.map m).sum := by
      intro l h
      apply sum_nonneg
      intro x hx
      obtain ⟨t, htl, rfl⟩ := List.mem_map.mp hx
      obtain ⟨a, -, hok, -, -, hm, -⟩ := (h t htl).around
      exact Rat.le_trans (Rat.le_trans hok.shape.nonneg hok.shape.total) hm
    have pa := pos l hta
    have pb := pos l' htb
    obtain ⟨a, ha, hoka, hv, hs, hn, h0, hm⟩ := iha hta
    obtain ⟨b, hb, hokb, hv', hs', hn', h0', hm'⟩ := ihb htb
    simp only [List.map_append, List.sum_append, List.length_append]
    refine ⟨a.add p b, by simp [Work.around, ha, hb], hoka.add hokb,
      by simp only [Around.add, hv, hv'], ?_⟩
    simp only [Around.add]
    by_cases hz : a.shape.isZero
    · have e : a.shape.add p b.shape = b.shape := by simp [Shape.add, hz]
      have h1 : a.shape.size = 0 := by rw [Shape.isZero_iff.mp hz]; rfl
      rw [e]
      exact ⟨by grind, by omega, fun h => by have := h0' h; omega, by grind⟩
    · by_cases hz' : b.shape.isZero
      · have e : a.shape.add p b.shape = a.shape := by simp [Shape.add, hz, hz']
        have h1 : b.shape.size = 0 := by rw [Shape.isZero_iff.mp hz']; rfl
        rw [e]
        exact ⟨by grind, by omega, fun h => by have := h0 h; omega, by grind⟩
      · have h1 := h0 (by simpa using hz)
        have h2 := h0' (by simpa using hz')
        have size : ∀ s n r, (Shape.sum s n r).size = s := fun _ _ _ => rfl
        have parts : ∀ s n r, (Shape.sum s n r).asSum p = (n, r) := fun _ _ _ => rfl
        simp only [Shape.add, hz, hz', Bool.false_eq_true, if_false, size, parts]
        exact ⟨by grind, by omega, fun _ => by omega, by grind⟩

/-- **The theorem for sums**, for terms of any kind. -/
theorem sum_within {p : Nat} (hp : 0 < p) {v s m : Work → Rat} {ts : List Work} {c : Work}
    {r : Rat} (ht : ∀ t ∈ ts, Term p t (v t) (s t) (m t)) (hc : Adds ts c) (hr : Runs p c r) :
    (r - (ts.map v).sum).abs ≤
      (1 + unit p) ^ (ts.length - 1) * (ts.map m).sum - (ts.map s).sum := by
  obtain ⟨a, ha, hok, hv, hs, hn, -, hm⟩ := hc.around ht
  have h := (hr.near hp ha).2.near
  rw [hv, Around.radius, hs, Shape.total_sum] at h
  have h0 := Rat.le_trans hok.shape.nonneg hok.shape.sum
  obtain ⟨k, hk⟩ := Nat.exists_eq_add_of_le hn
  have h1 : grown p (a.shape.asSum p).1 ≤ grown p (ts.length - 1) := by
    have hu := one_le_grown p (a.shape.asSum p).1
    have := mul_mono (by grind) (by decide) (Rat.le_refl (a := grown p (a.shape.asSum p).1))
      (one_le_grown p k)
    rw [hk, grown_add]; simpa using this
  have h2 := mul_mono (Rat.le_trans (by decide) (one_le_grown p (a.shape.asSum p).1)) h0 h1 hm
  have h3 : (1 + unit p) ^ (ts.length - 1) = grown p (ts.length - 1) :=
    (grown_eq ..).symm
  rw [h3]
  grind

theorem short_of_lt {p : Nat} {n : Int} (h : n.natAbs < 2 ^ p) : short p n = true := by
  by_cases h0 : n.natAbs = 0
  · simp [short, h0, Nat.two_pow_pos]
  · have : Nat.log2 n.natAbs + 1 - p = 0 := by
      have := (Nat.log2_lt h0).mpr h
      omega
    simp [short, this, Nat.mod_one, h]

theorem term_number {p : Nat} {n e : Int} (h : n.natAbs < 2 ^ p) :
    Term p (.number n e) (scaled n e) (scaled n e).abs (scaled n e).abs := by
  refine ⟨_, rfl, Around.ok_number .., ?_⟩
  unfold Around.number
  split
  · rename_i h0; subst h0
    simp [scaled, Rat.zero_mul, Shape.size, Shape.total, Shape.asSum]
  · split
    · rename_i h1; obtain ⟨rfl, rfl⟩ := h1
      simp only [Shape.size, Shape.total, Shape.asSum]
      decide +kernel
    · simp [short_of_lt h, Around.ofRadius, Shape.size, Shape.total, Shape.asSum, Rat.add_zero]

theorem term_product {p : Nat} {n e m f : Int} (h : n.natAbs < 2 ^ p) (h' : m.natAbs < 2 ^ p) :
    Term p (.mul (.number n e) (.number m f)) (scaled n e * scaled m f)
      (scaled n e * scaled m f).abs ((1 + unit p) * (scaled n e * scaled m f).abs) := by
  obtain ⟨a, ha, hoka, hv, hs, hm, h0⟩ := (term_number (e := e) h).around
  obtain ⟨b, hb, hokb, hv', hs', hm', h0'⟩ := (term_number (e := f) h').around
  have hu := unit_pos p
  have hA := Rat.abs_nonneg (x := scaled n e)
  have hB := Rat.abs_nonneg (x := scaled m f)
  have hA' := Rat.mul_nonneg (Rat.le_of_lt hu) hA
  have hB' := Rat.mul_nonneg (Rat.le_of_lt hu) hB
  have h9 : Work.around p (.mul (.number n e) (.number m f)) = some (a.mul p b) := by
    show (Work.around p (.number n e)).bind _ = _
    rw [ha]
    show (Work.around p (.number m f)).map _ = _
    rw [hb]; rfl
  refine ⟨a.mul p b, h9, hoka.mul hokb,
    by simp only [Around.mul, hv, hv'], ?_⟩
  rw [abs_mul]
  simp only [Around.mul]
  by_cases h1 : a.shape.isOne
  · have e1 : a.shape.mul p b.shape = b.shape := by simp [Shape.mul, h1]
    have e2 : (scaled n e).abs = 1 := by rw [← hs, Shape.isOne_iff.mp h1]; rfl
    rw [e1, e2]
    exact ⟨by grind, by grind, h0'⟩
  · by_cases h2 : b.shape.isOne
    · have e1 : a.shape.mul p b.shape = a.shape := by simp [Shape.mul, h1, h2]
      have e2 : (scaled m f).abs = 1 := by rw [← hs', Shape.isOne_iff.mp h2]; rfl
      rw [e1, e2]
      exact ⟨by grind, by grind, h0⟩
    · obtain ⟨h3, h4⟩ := Shape.total_mul (p := p) (a := a.shape) (b := b.shape)
        (by simpa using h1) (by simpa using h2)
      refine ⟨by rw [h3, hs, hs'], ?_, by simp [Shape.mul, h1, h2, Shape.asSum]⟩
      rw [h4]
      exact Rat.mul_le_mul_of_nonneg_left (mul_mono
        (Rat.le_trans hoka.shape.nonneg hoka.shape.total)
        (Rat.le_trans hokb.shape.nonneg hokb.shape.total) hm hm') (by grind)

/-- What a sum of `n` numbers may return, in any order: the usual bound with `n - 1`
    roundings. A number is given as `(m, e)`, which is `m * 2 ^ e`. -/
theorem numbers_within {p : Nat} (hp : 0 < p) {xs : List (Int × Int)} {c : Work} {r : Rat}
    (digits : ∀ x ∈ xs, x.1.natAbs < 2 ^ p)
    (hc : Adds (xs.map fun x => .number x.1 x.2) c) (hr : Runs p c r) :
    (r - (xs.map fun x => scaled x.1 x.2).sum).abs ≤
      ((1 + unit p) ^ (xs.length - 1) - 1) * (xs.map fun x => (scaled x.1 x.2).abs).sum := by
  let v : Work → Rat := fun t => match t with
    | .number n e => scaled n e
    | _ => 0
  have ht : ∀ t ∈ xs.map fun x => Work.number x.1 x.2, Term p t (v t) (v t).abs (v t).abs := by
    intro t ht
    obtain ⟨x, hx, rfl⟩ := List.mem_map.mp ht
    exact term_number (digits x hx)
  have := sum_within (v := v) (s := fun t => (v t).abs) (m := fun t => (v t).abs) hp ht hc hr
  simp only [List.map_map, List.length_map] at this
  have e : (v ∘ fun x : Int × Int => Work.number x.1 x.2) = fun x => scaled x.1 x.2 := rfl
  have e' : ((fun t => (v t).abs) ∘ fun x : Int × Int => Work.number x.1 x.2) =
      fun x => (scaled x.1 x.2).abs := rfl
  rw [e, e'] at this
  grind

theorem sum_mul (a : Rat) (l : List Rat) : (l.map (a * ·)).sum = a * l.sum := by
  induction l with
  | nil => simp
  | cons x l ih => simp only [List.map_cons, List.sum_cons, ih]; grind

/-- **The dot product.** What a sum of `n` products may return, in any order, with each
    product rounded or fused: `n` roundings. -/
theorem dot_within {p : Nat} (hp : 0 < p) {xs : List ((Int × Int) × (Int × Int))} {c : Work}
    {r : Rat} (digits : ∀ x ∈ xs, x.1.1.natAbs < 2 ^ p ∧ x.2.1.natAbs < 2 ^ p)
    (hc : Adds (xs.map fun x => .mul (.number x.1.1 x.1.2) (.number x.2.1 x.2.2)) c)
    (hr : Runs p c r) :
    (r - (xs.map fun x => scaled x.1.1 x.1.2 * scaled x.2.1 x.2.2).sum).abs ≤
      ((1 + unit p) ^ xs.length - 1) *
        (xs.map fun x => (scaled x.1.1 x.1.2 * scaled x.2.1 x.2.2).abs).sum := by
  let v : Work → Rat := fun t => match t with
    | .mul (.number n e) (.number m f) => scaled n e * scaled m f
    | _ => 0
  let term : (Int × Int) × (Int × Int) → Work := fun x =>
    .mul (.number x.1.1 x.1.2) (.number x.2.1 x.2.2)
  have ht : ∀ t ∈ xs.map term, Term p t (v t) (v t).abs ((1 + unit p) * (v t).abs) := by
    intro t ht
    obtain ⟨x, hx, rfl⟩ := List.mem_map.mp ht
    exact term_product (digits x hx).1 (digits x hx).2
  have := sum_within (v := v) (s := fun t => (v t).abs)
    (m := fun t => (1 + unit p) * (v t).abs) hp ht hc hr
  have e : ((xs.map term).map fun t => (1 + unit p) * (v t).abs).sum =
      (1 + unit p) * ((xs.map term).map fun t => (v t).abs).sum := by
    rw [← sum_mul, List.map_map, List.map_map, List.map_map]; rfl
  rw [e] at this
  simp only [List.map_map, List.length_map] at this
  have e1 : (v ∘ term) = fun x => scaled x.1.1 x.1.2 * scaled x.2.1 x.2.2 := rfl
  have e2 : ((fun t => (v t).abs) ∘ term) =
      fun x => (scaled x.1.1 x.1.2 * scaled x.2.1 x.2.2).abs := rfl
  rw [e1, e2] at this
  cases xs with
  | nil =>
    simp only [List.map_nil, List.sum_nil, List.length_nil] at this ⊢
    grind
  | cons x xs =>
    simp only [List.length_cons, Nat.add_sub_cancel] at this ⊢
    rw [Rat.pow_succ]
    grind

theorem diff_le_two {a b e B : Rat} (h1 : (a - e).abs ≤ B) (h2 : (b - e).abs ≤ B) :
    (a - b).abs ≤ 2 * B := by
  have hsub : a - b = (a - e) + -(b - e) := by grind
  rw [hsub]
  have htri := abs_add (a - e) (-(b - e))
  rw [Rat.abs_neg] at htri
  grind

/-- **Difference between two reorderings of a sum** of `n` numbers (for example, the
    original order and a split, reordered, or vector reduction): at most
    `2 * ((1 + u)^(n - 1) - 1)` times the sum of absolute values. -/
theorem numbers_diff_within {p : Nat} (hp : 0 < p) {xs : List (Int × Int)}
    {c₁ c₂ : Work} {r₁ r₂ : Rat} (digits : ∀ x ∈ xs, x.1.natAbs < 2 ^ p)
    (hc₁ : Adds (xs.map fun x => .number x.1 x.2) c₁)
    (hc₂ : Adds (xs.map fun x => .number x.1 x.2) c₂)
    (hr₁ : Runs p c₁ r₁) (hr₂ : Runs p c₂ r₂) :
    (r₁ - r₂).abs ≤
      2 * ((1 + unit p) ^ (xs.length - 1) - 1) * (xs.map fun x => (scaled x.1 x.2).abs).sum := by
  have h1 := numbers_within hp digits hc₁ hr₁
  have h2 := numbers_within hp digits hc₂ hr₂
  have h := diff_le_two h1 h2
  grind

/-- **Difference between two reorderings of a dot product** of `n` products (with each
    product rounded or fused): at most `2 * ((1 + u)^n - 1)` times the sum of absolute
    values of the products. -/
theorem dot_diff_within {p : Nat} (hp : 0 < p) {xs : List ((Int × Int) × (Int × Int))}
    {c₁ c₂ : Work} {r₁ r₂ : Rat}
    (digits : ∀ x ∈ xs, x.1.1.natAbs < 2 ^ p ∧ x.2.1.natAbs < 2 ^ p)
    (hc₁ : Adds (xs.map fun x => .mul (.number x.1.1 x.1.2) (.number x.2.1 x.2.2)) c₁)
    (hc₂ : Adds (xs.map fun x => .mul (.number x.1.1 x.1.2) (.number x.2.1 x.2.2)) c₂)
    (hr₁ : Runs p c₁ r₁) (hr₂ : Runs p c₂ r₂) :
    (r₁ - r₂).abs ≤
      2 * ((1 + unit p) ^ xs.length - 1) *
        (xs.map fun x => (scaled x.1.1 x.1.2 * scaled x.2.1 x.2.2).abs).sum := by
  have h1 := dot_within hp digits hc₁ hr₁
  have h2 := dot_within hp digits hc₂ hr₂
  have h := diff_le_two h1 h2
  grind

end Loopty
