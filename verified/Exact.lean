import Rounding
import Run

/-!
When every compiler has to return exactly the right value.

`exact_in_any_order`: if all numbers of a calculation lie on a grid, and the sum
of the sizes of its terms is less than `2 ^ digits` steps of the grid, then no step
rounds, however the calculation is regrouped and fused.
-/

namespace Loopty

/-! ## Powers of two -/

theorem two_pow_pos (e : Int) : (0 : Rat) < 2 ^ e := Rat.zpow_pos (by decide)

theorem two_pow_add (a b : Int) : (2 : Rat) ^ (a + b) = 2 ^ a * 2 ^ b :=
  Rat.zpow_add (by decide) a b

theorem two_pow_nat (n : Nat) : (2 : Rat) ^ (n : Int) = ((2 ^ n : Nat) : Rat) := by
  rw [Rat.zpow_natCast]; simp [Rat.natCast_pow]

/-- A finer grid holds the points of a coarser one. -/
theorem two_pow_split {g e : Int} (h : g ≤ e) :
    (2 : Rat) ^ e = ((2 ^ (e - g).toNat : Nat) : Rat) * 2 ^ g := by
  rw [← two_pow_nat, ← two_pow_add]
  congr 1
  omega

theorem two_pow_le {a b : Int} (h : a ≤ b) : (2 : Rat) ^ a ≤ 2 ^ b := by
  rw [two_pow_split h]
  have h1 : (1 : Rat) ≤ ((2 ^ (b - a).toNat : Nat) : Rat) := by
    exact_mod_cast Nat.one_le_two_pow
  have := Rat.mul_le_mul_of_nonneg_right h1 (Rat.le_of_lt (two_pow_pos a))
  simpa using this

/-! ## Three measures of a calculation

No regrouping makes one of them worse. -/

/-- The sum of the sizes of the terms, as if nothing cancelled. -/
def Calc.size : Calc → Rat
  | number n e => scaled n.natAbs e
  | neg a => a.size
  | add a b => a.size + b.size
  | mul a b => a.size * b.size

/-- No step of the calculation, in any grouping, has a finer grid than this. -/
def Calc.low : Calc → Int
  | number _ e => min e 0
  | neg a => a.low
  | add a b => min a.low b.low
  | mul a b => a.low + b.low

/-- No step of the calculation, in any grouping, has a coarser grid than this. -/
def Calc.high : Calc → Int
  | number _ e => max e 0
  | neg a => a.high
  | add a b => max a.high b.high
  | mul a b => a.high + b.high

/-- The condition of the theorem. -/
structure Calc.Fits (F : Format) (c : Calc) : Prop where
  size : c.size < 2 ^ (F.digits : Int) * 2 ^ c.grid
  low : F.low ≤ c.low
  high : c.high ≤ F.high

theorem Calc.low_le (c : Calc) : c.low ≤ c.grid ∧ c.low ≤ 0 := by
  induction c <;> simp only [Calc.low, Calc.grid] <;> omega

theorem Calc.le_high (c : Calc) : c.grid ≤ c.high ∧ 0 ≤ c.high := by
  induction c <;> simp only [Calc.high, Calc.grid] <;> omega

/-- The value is a whole number of steps of the grid, and so is the size, which is
    the larger one. -/
theorem Calc.on_grid (c : Calc) : ∃ (n : Int) (s : Nat),
    c.value = scaled n c.grid ∧ c.size = scaled s c.grid ∧ n.natAbs ≤ s := by
  induction c with
  | number n e => exact ⟨n, n.natAbs, rfl, rfl, Nat.le_refl _⟩
  | neg a ih =>
    obtain ⟨n, s, h₁, h₂, h₃⟩ := ih
    refine ⟨-n, s, ?_, h₂, by omega⟩
    simp [Calc.value, Calc.grid, h₁, scaled, Rat.neg_mul]
  | mul a b iha ihb =>
    obtain ⟨n, s, h₁, h₂, h₃⟩ := iha
    obtain ⟨n', s', h₁', h₂', h₃'⟩ := ihb
    refine ⟨n * n', s * s', ?_, ?_, by rw [Int.natAbs_mul]; exact Nat.mul_le_mul h₃ h₃'⟩
    · simp only [Calc.value, Calc.grid, h₁, h₁', scaled, two_pow_add, Rat.intCast_mul]; grind
    · simp only [Calc.size, Calc.grid, h₂, h₂', scaled, two_pow_add, Int.natCast_mul,
        Rat.intCast_mul]; grind
  | add a b iha ihb =>
    obtain ⟨n, s, h₁, h₂, h₃⟩ := iha
    obtain ⟨n', s', h₁', h₂', h₃'⟩ := ihb
    have ha := two_pow_split (Int.min_le_left a.grid b.grid)
    have hb := two_pow_split (Int.min_le_right a.grid b.grid)
    generalize 2 ^ (a.grid - min a.grid b.grid).toNat = k at ha
    generalize 2 ^ (b.grid - min a.grid b.grid).toNat = k' at hb
    refine ⟨n * k + n' * k', s * k + s' * k', ?_, ?_, ?_⟩
    · simp only [Calc.value, Calc.grid, h₁, h₁', scaled, ha, hb, Rat.intCast_mul,
        Rat.intCast_add, Rat.intCast_natCast]; grind
    · simp only [Calc.size, Calc.grid, h₂, h₂', scaled, ha, hb, Rat.intCast_mul, Rat.intCast_add,
        Rat.intCast_natCast, Int.natCast_mul, Int.natCast_add]; grind
    · have h₄ := Nat.mul_le_mul_right k h₃
      have h₅ := Nat.mul_le_mul_right k' h₃'
      have := Int.natAbs_add_le (n * k) (n' * k')
      simp only [Int.natAbs_mul, Int.natAbs_natCast] at this
      omega

theorem Calc.size_nonneg (c : Calc) : 0 ≤ c.size := by
  obtain ⟨_, s, _, h, _⟩ := c.on_grid
  rw [h]
  exact Rat.mul_nonneg (by exact_mod_cast Nat.zero_le s) (Rat.le_of_lt (two_pow_pos _))

/-- A calculation of size zero has the value zero, and any other one is at least
    one step of its grid in size. -/
theorem Calc.zero_or_step (c : Calc) : (c.size = 0 ∧ c.value = 0) ∨ 2 ^ c.grid ≤ c.size := by
  obtain ⟨n, s, h₁, h₂, h₃⟩ := c.on_grid
  rcases Nat.eq_zero_or_pos s with rfl | hs
  · have : n = 0 := by omega
    subst this
    left
    simp [h₁, h₂, scaled]
  · right
    have h : (1 : Rat) ≤ ((s : Int) : Rat) := by exact_mod_cast hs
    have := Rat.mul_le_mul_of_nonneg_right h (Rat.le_of_lt (two_pow_pos c.grid))
    simpa [h₂, scaled] using this

/-! ## No step rounds -/

theorem Calc.Fits.holds {F : Format} {c : Calc} (h : c.Fits F) : F.Holds c.value := by
  obtain ⟨n, s, h₁, h₂, h₃⟩ := c.on_grid
  refine ⟨n, c.grid, h₁, ?_, ?_, ?_⟩
  · have := h.size
    rw [h₂, scaled, two_pow_nat] at this
    have := Rat.lt_of_mul_lt_mul_right this (Rat.le_of_lt (two_pow_pos _))
    have : s < 2 ^ F.digits := by exact_mod_cast this
    omega
  · have := h.low; have := c.low_le; omega
  · have := h.high; have := c.le_high; omega

theorem Calc.Fits.of_add {F : Format} {a b : Calc} (h : (Calc.add a b).Fits F) :
    a.Fits F ∧ b.Fits F := by
  obtain ⟨hs, hl, hh⟩ := h
  simp only [Calc.size, Calc.low, Calc.high, Calc.grid] at hs hl hh
  have ha := a.size_nonneg
  have hb := b.size_nonneg
  have h2 := Rat.le_of_lt (two_pow_pos F.digits)
  have h3 := Rat.mul_le_mul_of_nonneg_left (two_pow_le (Int.min_le_left a.grid b.grid)) h2
  have h4 := Rat.mul_le_mul_of_nonneg_left (two_pow_le (Int.min_le_right a.grid b.grid)) h2
  exact ⟨⟨by grind, by omega, by omega⟩, ⟨by grind, by omega, by omega⟩⟩

theorem Calc.Fits.of_mul {F : Format} {a b : Calc} (h : (Calc.mul a b).Fits F) :
    a.Fits F ∨ (b.Fits F ∧ b.value = 0) := by
  obtain ⟨hs, hl, hh⟩ := h
  simp only [Calc.size, Calc.low, Calc.high, Calc.grid] at hs hl hh
  have := a.low_le; have := b.low_le; have := a.le_high; have := b.le_high
  rcases b.zero_or_step with ⟨hb, hv⟩ | hb
  · right
    refine ⟨⟨?_, by omega, by omega⟩, hv⟩
    rw [hb]
    exact Rat.mul_pos (two_pow_pos _) (two_pow_pos _)
  · left
    refine ⟨?_, by omega, by omega⟩
    have h1 := Rat.mul_le_mul_of_nonneg_left hb a.size_nonneg
    rw [two_pow_add] at hs
    refine Rat.lt_of_mul_lt_mul_right (c := 2 ^ b.grid) ?_ (Rat.le_of_lt (two_pow_pos _))
    grind

theorem Calc.Fits.mul_comm {F : Format} {a b : Calc} (h : (Calc.mul a b).Fits F) :
    (Calc.mul b a).Fits F := by
  obtain ⟨hs, hl, hh⟩ := h
  simp only [Calc.size, Calc.low, Calc.high, Calc.grid] at hs hl hh
  exact ⟨by simpa only [Calc.size, Calc.grid, Rat.mul_comm b.size, Int.add_comm b.grid] using hs,
    by simp only [Calc.low]; omega, by simp only [Calc.high]; omega⟩

/-- Both factors come out exact, or one of them comes out as zero. -/
theorem product_exact {F : Format} {a b : Calc} {x y : Rat} (h : (Calc.mul a b).Fits F)
    (ha : a.Fits F → x = a.value) (hb : b.Fits F → y = b.value) :
    x * y = a.value * b.value := by
  rcases h.of_mul with h₁ | ⟨h₁, h₂⟩
  · rcases h.mul_comm.of_mul with h₃ | ⟨h₃, h₄⟩
    · rw [ha h₁, hb h₃]
    · rw [ha h₃, h₄, Rat.zero_mul, Rat.zero_mul]
  · rw [hb h₁, h₂, Rat.mul_zero, Rat.mul_zero]

/-- A calculation that fits is exact as it stands. -/
theorem Calc.Fits.exact {F : Format} {c : Calc} {r : Rat} (h : c.Fits F)
    (hr : Returns F.Keeps c r) : r = c.value := by
  induction hr with
  | number hs => exact hs h.holds
  | neg _ ih => rw [ih ⟨h.size, h.low, h.high⟩]; rfl
  | add _ _ hs iha ihb =>
    obtain ⟨h₁, h₂⟩ := h.of_add
    rw [iha h₁, ihb h₂] at hs
    exact hs h.holds
  | mul _ _ hs iha ihb =>
    rw [product_exact h iha ihb] at hs
    exact hs h.holds
  | fused _ _ _ hs iha ihb ihc =>
    obtain ⟨h₁, h₂⟩ := h.of_add
    rw [product_exact h₁ iha ihb, ihc h₂] at hs
    exact hs h.holds

/-! ## Regrouping makes nothing worse -/

/-- The same value, and no measure is worse. -/
structure Calc.NoWorse (c c' : Calc) : Prop where
  value : c'.value = c.value
  size : c'.size ≤ c.size
  grid : c.grid ≤ c'.grid
  low : c.low ≤ c'.low
  high : c'.high ≤ c.high

theorem Regroups.no_worse {c c' : Calc} (h : Regroups c c') : c.NoWorse c' := by
  induction h with
  | refl a => exact ⟨rfl, Rat.le_refl, Int.le_refl _, Int.le_refl _, Int.le_refl _⟩
  | trans _ _ h h' =>
    exact ⟨h'.value.trans h.value, Rat.le_trans h'.size h.size, Int.le_trans h.grid h'.grid,
      Int.le_trans h.low h'.low, Int.le_trans h'.high h.high⟩
  | in_neg _ h => exact ⟨by simp [Calc.value, h.value], h.size, h.grid, h.low, h.high⟩
  | in_add _ _ h h' =>
    obtain ⟨v, s, g, l, u⟩ := h
    obtain ⟨v', s', g', l', u'⟩ := h'
    constructor <;> simp only [Calc.value, Calc.size, Calc.grid, Calc.low, Calc.high] <;>
      first | omega | grind
  | @in_mul a a' b b' _ _ h h' =>
    obtain ⟨v, s, g, l, u⟩ := h
    obtain ⟨v', s', g', l', u'⟩ := h'
    refine ⟨by simp [Calc.value, v, v'], ?_, ?_, ?_, ?_⟩ <;>
      simp only [Calc.size, Calc.grid, Calc.low, Calc.high]
    · exact Rat.le_trans (Rat.mul_le_mul_of_nonneg_right s b'.size_nonneg)
        (Rat.mul_le_mul_of_nonneg_left s' a.size_nonneg)
    all_goals omega
  | cancel a =>
    have := a.size_nonneg; have := a.low_le; have := a.le_high
    constructor <;> simp only [Calc.value, Calc.size, Calc.grid, Calc.low, Calc.high, scaled] <;>
      first | omega | grind
  | mul_zero a e =>
    have := a.low_le; have := a.le_high
    constructor <;> simp only [Calc.value, Calc.size, Calc.grid, Calc.low, Calc.high, scaled] <;>
      first | omega | simp
  | zero a =>
    have := a.low_le; have := a.le_high
    constructor <;> simp only [Calc.value, Calc.size, Calc.grid, Calc.low, Calc.high, scaled] <;>
      first | omega | simp [Rat.add_zero]
  | zero' a e =>
    constructor <;> simp only [Calc.value, Calc.size, Calc.grid, Calc.low, Calc.high, scaled] <;>
      first | omega | simp [Rat.add_zero]
  | one a =>
    constructor <;> simp only [Calc.value, Calc.size, Calc.grid, Calc.low, Calc.high, scaled] <;>
      first | omega | simp
  | one' a =>
    constructor <;> simp only [Calc.value, Calc.size, Calc.grid, Calc.low, Calc.high, scaled] <;>
      first | omega | simp
  | fold_add n m e =>
    have h : (((n + m).natAbs : Int) : Rat) ≤ ((n.natAbs : Int) : Rat) + ((m.natAbs : Int) : Rat) := by
      rw [← Rat.intCast_add, Rat.intCast_le_intCast]; omega
    have h := Rat.mul_le_mul_of_nonneg_right h (Rat.le_of_lt (two_pow_pos e))
    constructor <;> simp only [Calc.value, Calc.size, Calc.grid, Calc.low, Calc.high, scaled,
      Rat.intCast_add] <;> first | omega | grind
  | split n m e =>
    have h : (((n + m : Int).natAbs : Int) : Rat) = (((n : Int).natAbs : Int) : Rat) +
        (((m : Int).natAbs : Int) : Rat) := by
      rw [← Rat.intCast_add, Rat.intCast_inj]; omega
    constructor <;> simp only [Calc.value, Calc.size, Calc.grid, Calc.low, Calc.high, scaled,
      Rat.intCast_add, h] <;> first | omega | grind
  | fold_mul n m e f =>
    constructor <;> simp only [Calc.value, Calc.size, Calc.grid, Calc.low, Calc.high, scaled,
      Rat.intCast_mul, two_pow_add, Int.natAbs_mul, Int.natCast_mul] <;> first | omega | grind
  | neg_number n e =>
    constructor <;> simp only [Calc.value, Calc.size, Calc.grid, Calc.low, Calc.high, scaled,
      Rat.intCast_neg, Int.natAbs_neg] <;> first | omega | grind
  | neg_number' n e =>
    constructor <;> simp only [Calc.value, Calc.size, Calc.grid, Calc.low, Calc.high, scaled,
      Rat.intCast_neg, Int.natAbs_neg] <;> first | omega | grind
  | _ =>
    constructor <;> simp only [Calc.value, Calc.size, Calc.grid, Calc.low, Calc.high] <;>
      first | omega | grind

theorem Calc.Fits.regrouped {F : Format} {c c' : Calc} (h : c.Fits F) (hc : Regroups c c') :
    c'.Fits F := by
  have hn := hc.no_worse
  refine ⟨?_, Int.le_trans h.low hn.low, Int.le_trans hn.high h.high⟩
  have h1 := Rat.mul_le_mul_of_nonneg_left (two_pow_le hn.grid)
    (Rat.le_of_lt (two_pow_pos F.digits))
  have := h.size
  have := hn.size
  grind

/-- **The theorem.** If a calculation fits, then every regrouping of it, with every
    choice of rounding and fusing, returns its exact value. -/
theorem exact_in_any_order {F : Format} {c c' : Calc} {r : Rat} (h : c.Fits F)
    (hc : Regroups c c') (hr : Returns F.Keeps c' r) : r = c.value :=
  ((h.regrouped hc).exact hr).trans hc.no_worse.value

/-! ## Sums

The same for a sum of given terms. `Sums` is every way to add them. -/

theorem sum_perm {s t : List Rat} (h : s.Perm t) : s.sum = t.sum := by
  induction h with
  | nil => rfl
  | cons x _ ih => simp [ih]
  | swap x y l => simp only [List.sum_cons]; grind
  | trans _ _ ih ih' => exact ih.trans ih'

theorem Sums.measures {g : Int} {ts : List Calc} {c : Calc} (h : Sums g ts c) :
    c.value = (ts.map (·.value)).sum ∧ c.size = (ts.map (·.size)).sum ∧
    (∀ l, l ≤ g → (∀ t ∈ ts, l ≤ t.grid) → l ≤ c.grid) ∧
    (∀ l, l ≤ g → l ≤ 0 → (∀ t ∈ ts, l ≤ t.low) → l ≤ c.low) ∧
    (∀ u, g ≤ u → 0 ≤ u → (∀ t ∈ ts, t.high ≤ u) → c.high ≤ u) := by
  induction h with
  | term t => simp [Rat.add_zero]
  | zero =>
    refine ⟨by simp [Calc.value, scaled], by simp [Calc.size, scaled], ?_, ?_, ?_⟩ <;>
      simp only [Calc.grid, Calc.low, Calc.high] <;> intros <;> omega
  | add _ _ iha ihb =>
    obtain ⟨v, s, g, l, u⟩ := iha
    obtain ⟨v', s', g', l', u'⟩ := ihb
    refine ⟨?_, ?_, fun k h₁ h => ?_, fun k h₁ h₂ h => ?_, fun k h₁ h₂ h => ?_⟩
    · simp [Calc.value, v, v']
    · simp [Calc.size, s, s']
    · have := g k h₁ fun t ht => h t (List.mem_append_left _ ht)
      have := g' k h₁ fun t ht => h t (List.mem_append_right _ ht)
      simp only [Calc.grid]; omega
    · have := l k h₁ h₂ fun t ht => h t (List.mem_append_left _ ht)
      have := l' k h₁ h₂ fun t ht => h t (List.mem_append_right _ ht)
      simp only [Calc.low]; omega
    · have := u k h₁ h₂ fun t ht => h t (List.mem_append_left _ ht)
      have := u' k h₁ h₂ fun t ht => h t (List.mem_append_right _ ht)
      simp only [Calc.high]; omega
  | perm hp _ ih =>
    obtain ⟨v, s, g, l, u⟩ := ih
    refine ⟨v.trans (sum_perm (hp.map _)), s.trans (sum_perm (hp.map _)), ?_, ?_, ?_⟩
    · exact fun k h₁ h => g k h₁ fun t ht => h t (hp.mem_iff.mp ht)
    · exact fun k h₁ h₂ h => l k h₁ h₂ fun t ht => h t (hp.mem_iff.mp ht)
    · exact fun k h₁ h₂ h => u k h₁ h₂ fun t ht => h t (hp.mem_iff.mp ht)

/-- **The theorem for sums.** The terms are whole multiples of one step `2 ^ g`, and
    their sizes add up to less than `2 ^ digits` steps. Then every way to add them,
    from any zeros, with any rounding and fusing, returns the exact sum. -/
theorem sum_in_any_order {F : Format} {g : Int} {ts : List Calc} {c : Calc} {r : Rat}
    (grid : ∀ t ∈ ts, g ≤ t.grid)
    (size : (ts.map (·.size)).sum < 2 ^ (F.digits : Int) * 2 ^ g)
    (low : F.low ≤ g ∧ F.low ≤ 0 ∧ ∀ t ∈ ts, F.low ≤ t.low)
    (high : g ≤ F.high ∧ 0 ≤ F.high ∧ ∀ t ∈ ts, t.high ≤ F.high)
    (hc : Sums g ts c) (hr : Returns F.Keeps c r) : r = (ts.map (·.value)).sum := by
  obtain ⟨hv, hs, hg, hl, hh⟩ := hc.measures
  have h1 := Rat.mul_le_mul_of_nonneg_left (two_pow_le (hg g (Int.le_refl _) grid))
    (Rat.le_of_lt (two_pow_pos F.digits))
  have hf : c.Fits F := ⟨by rw [hs]; exact Std.lt_of_lt_of_le size h1,
    hl _ low.1 low.2.1 low.2.2, hh _ high.1 high.2.1 high.2.2⟩
  rw [hf.exact hr, hv]

/-- The terms added from the last to the first. -/
def inARow (g : Int) : List Calc → Calc
  | [] => .number 0 g
  | t :: ts => .add t (inARow g ts)

/-- One calculation can be made into the other, and back. -/
def Same (a b : Calc) : Prop := Regroups a b ∧ Regroups b a

theorem Same.trans {a b c : Calc} (h : Same a b) (h' : Same b c) : Same a c :=
  ⟨.trans h.1 h'.1, .trans h'.2 h.2⟩

theorem Same.add {a a' b b' : Calc} (h : Same a a') (h' : Same b b') :
    Same (.add a b) (.add a' b') := ⟨.in_add h.1 h'.1, .in_add h.2 h'.2⟩

theorem Same.refl (a : Calc) : Same a a := ⟨.refl a, .refl a⟩

theorem Same.comm (a b : Calc) : Same (.add a b) (.add b a) := ⟨.add_comm a b, .add_comm b a⟩

theorem Same.assoc (a b c : Calc) : Same (.add (.add a b) c) (.add a (.add b c)) :=
  ⟨.add_assoc a b c, .add_assoc' a b c⟩

theorem Same.zero {g : Int} {a : Calc} (h : a.grid = g) : Same a (.add a (.number 0 g)) :=
  ⟨h ▸ .zero a, .zero' a g⟩

theorem inARow_grid {g : Int} {ts : List Calc} (h : ∀ t ∈ ts, t.grid = g) :
    (inARow g ts).grid = g := by
  induction ts with
  | nil => rfl
  | cons t ts ih =>
    simp only [List.mem_cons, forall_eq_or_imp] at h
    simp [inARow, Calc.grid, h.1, ih h.2]

theorem inARow_append {g : Int} {s t : List Calc} (hs : ∀ x ∈ s, x.grid = g)
    (ht : ∀ x ∈ t, x.grid = g) :
    Same (.add (inARow g s) (inARow g t)) (inARow g (s ++ t)) := by
  induction s with
  | nil =>
    have h := Same.zero (inARow_grid ht)
    exact (Same.comm _ _).trans ⟨h.2, h.1⟩
  | cons x s ih =>
    simp only [List.mem_cons, forall_eq_or_imp] at hs
    exact (Same.assoc _ _ _).trans ((Same.refl x).add (ih hs.2))

theorem inARow_perm {g : Int} {s t : List Calc} (h : s.Perm t) :
    Same (inARow g s) (inARow g t) := by
  induction h with
  | nil => exact .refl _
  | cons x _ ih => exact (Same.refl x).add ih
  | swap x y l =>
    exact (Same.trans ⟨.add_assoc' .., .add_assoc ..⟩ ((Same.comm y x).add (.refl _))).trans
      (Same.assoc _ _ _)
  | trans _ _ ih ih' => exact ih.trans ih'

theorem Sums.inARow {g : Int} {ts : List Calc} {c : Calc} (h : Sums g ts c)
    (hg : ∀ t ∈ ts, t.grid = g) : Same c (inARow g ts) := by
  induction h with
  | term t => exact Same.zero (hg t (by simp))
  | zero => exact .refl _
  | add _ _ iha ihb =>
    have hs := fun x hx => hg x (List.mem_append_left _ hx)
    have ht := fun x hx => hg x (List.mem_append_right _ hx)
    exact ((iha hs).add (ihb ht)).trans (inARow_append hs ht)
  | perm hp _ ih => exact (ih fun x hx => hg x (hp.mem_iff.mp hx)).trans (inARow_perm hp)

/-- `Regroups` leaves nothing out: it makes any sum of the terms into any other. -/
theorem Sums.regroups {g : Int} {ts : List Calc} {c c' : Calc} (h : Sums g ts c)
    (h' : Sums g ts c') (hg : ∀ t ∈ ts, t.grid = g) : Regroups c c' :=
  .trans (h.inARow hg).1 (h'.inARow hg).2

end Loopty
