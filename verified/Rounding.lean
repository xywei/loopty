import Value

/-!
What a compiled sum of products may return.

This file holds only definitions. A kernel writes a calculation: which numbers
are added and multiplied, and in which order. A compiler may regroup it, and it
may round each step or fuse a product into the sum that follows. `Regroups` says
which calculations it may choose, and `Returns` says what each of them may give.
-/

namespace Loopty

/-! ## Calculations -/

/-- A calculation with `+`, `*` and a change of sign, as it is written. -/
inductive Calc where
  /-- The number `scaled n e`: an input or a literal. -/
  | number (n e : Int)
  | neg (a : Calc)
  | add (a b : Calc)
  | mul (a b : Calc)
  deriving Repr

/-- Its exact value. -/
def Calc.value : Calc → Rat
  | number n e => scaled n e
  | neg a => -a.value
  | add a b => a.value + b.value
  | mul a b => a.value * b.value

/-- All its numbers are whole multiples of `2 ^ grid`. -/
def Calc.grid : Calc → Int
  | number _ e => e
  | neg a => a.grid
  | add a b => min a.grid b.grid
  | mul a b => a.grid + b.grid

/-- The operations `+`, `-` and `*`, made of three. Any other one gives `none`. -/
def ofThree {V : Type} (number : Int → Int → V) (neg : V → V) (add mul : V → V → V)
    (literals : Literals) : Interp (Option V) where
  index i := some (number i 0)
  lit text := (literals.lookup text).map fun v => number v.1 v.2
  un op a := if op = "-" then a.map neg else none
  bin op a b :=
    if op = "cast" then a else a.bind fun a => b.bind fun b =>
    if op = "+" then some (add a b) else
    if op = "*" then some (mul a b) else
    if op = "-" then some (add a (neg b)) else none
  tern _ _ _ _ := none
  store _ v := v

/-- What a kernel calculates, in the order the kernel writes. -/
def written : Literals → Interp (Option Calc) := ofThree .number .neg .add .mul

/-! ## Regrouping -/

/-- What a compiler may make of a calculation when it treats numbers as exact
    (`-ffast-math`, `-fassociative-math`), and also when it only splits a sum into
    lanes. The lanes of a vector sum start from zero, which `zero` allows. -/
inductive Regroups : Calc → Calc → Prop
  | refl (a) : Regroups a a
  | trans {a b c} : Regroups a b → Regroups b c → Regroups a c
  -- inside a larger calculation
  | in_neg {a a'} : Regroups a a' → Regroups (.neg a) (.neg a')
  | in_add {a a' b b'} : Regroups a a' → Regroups b b' → Regroups (.add a b) (.add a' b')
  | in_mul {a a' b b'} : Regroups a a' → Regroups b b' → Regroups (.mul a b) (.mul a' b')
  -- the order of sums and products
  | add_comm (a b) : Regroups (.add a b) (.add b a)
  | add_assoc (a b c) : Regroups (.add (.add a b) c) (.add a (.add b c))
  | add_assoc' (a b c) : Regroups (.add a (.add b c)) (.add (.add a b) c)
  | mul_comm (a b) : Regroups (.mul a b) (.mul b a)
  | mul_assoc (a b c) : Regroups (.mul (.mul a b) c) (.mul a (.mul b c))
  | mul_assoc' (a b c) : Regroups (.mul a (.mul b c)) (.mul (.mul a b) c)
  -- a common factor
  | expand (a b c) : Regroups (.mul a (.add b c)) (.add (.mul a b) (.mul a c))
  | factor (a b c) : Regroups (.add (.mul a b) (.mul a c)) (.mul a (.add b c))
  -- zero and one
  | zero (a) : Regroups a (.add a (.number 0 a.grid))
  | zero' (a e) : Regroups (.add a (.number 0 e)) a
  | one (a) : Regroups a (.mul a (.number 1 0))
  | one' (a) : Regroups (.mul a (.number 1 0)) a
  | mul_zero (a e) : Regroups (.mul a (.number 0 e)) (.number 0 (a.grid + e))
  | cancel (a) : Regroups (.add a (.neg a)) (.number 0 a.grid)
  -- constants: `x + x` for `x * 2`, and back
  | fold_add (n m e) : Regroups (.add (.number n e) (.number m e)) (.number (n + m) e)
  | fold_mul (n m e f) : Regroups (.mul (.number n e) (.number m f)) (.number (n * m) (e + f))
  | split (n m : Nat) (e) : Regroups (.number (n + m) e) (.add (.number n e) (.number m e))
  | neg_number (n e) : Regroups (.neg (.number n e)) (.number (-n) e)
  | neg_number' (n e) : Regroups (.number (-n) e) (.neg (.number n e))
  -- signs
  | neg_neg (a) : Regroups (.neg (.neg a)) a
  | neg_neg' (a) : Regroups a (.neg (.neg a))
  | neg_add (a b) : Regroups (.neg (.add a b)) (.add (.neg a) (.neg b))
  | neg_add' (a b) : Regroups (.add (.neg a) (.neg b)) (.neg (.add a b))
  | neg_mul (a b) : Regroups (.neg (.mul a b)) (.mul (.neg a) b)
  | neg_mul' (a b) : Regroups (.mul (.neg a) b) (.neg (.mul a b))

/-- `Sums g terms c`: the calculation `c` adds the terms, each of them once, in some
    order and some grouping. Any part of the sum, such as one lane of a vector, may
    start from a zero. The number `g` only says how that zero is written. -/
inductive Sums (g : Int) : List Calc → Calc → Prop
  | term (t) : Sums g [t] t
  | zero : Sums g [] (.number 0 g)
  | add {s t a b} : Sums g s a → Sums g t b → Sums g (s ++ t) (.add a b)
  | perm {s t a} : s.Perm t → Sums g s a → Sums g t a

/-! ## Rounding -/

/-- `Returns step c r`: a run of the calculation `c` may return `r`. The rule for
    one rounded step is `step`: it relates the exact result of the step to what
    the machine may give for it. An input is rounded when it is read. A product
    that is added to something may be fused, which leaves out its rounding. A
    change of sign is exact. -/
inductive Returns (step : Rat → Rat → Prop) : Calc → Rat → Prop
  | number {n e r} : step (scaled n e) r → Returns step (.number n e) r
  | neg {a x} : Returns step a x → Returns step (.neg a) (-x)
  | add {a b x y r} : Returns step a x → Returns step b y → step (x + y) r →
      Returns step (.add a b) r
  | mul {a b x y r} : Returns step a x → Returns step b y → step (x * y) r →
      Returns step (.mul a b) r
  | fused {a b c x y z r} : Returns step a x → Returns step b y → Returns step c z →
      step (x * y + z) r → Returns step (.add (.mul a b) c) r

/-- The numbers of a format, without the subnormal ones, infinities and NaN:
    `scaled n e` with fewer than `2 ^ digits` for the size of `n`, and `e` between
    `low` and `high`. -/
structure Format where
  digits : Nat
  low : Int
  high : Int

def float16 : Format := ⟨11, -14, 5⟩
def bfloat16 : Format := ⟨8, -126, 120⟩
def float32 : Format := ⟨24, -126, 104⟩
def float64 : Format := ⟨53, -1022, 971⟩
/-- Signed integers. The sign takes one bit. -/
def int32 : Format := ⟨31, 0, 0⟩
def int64 : Format := ⟨63, 0, 0⟩

def Format.Holds (F : Format) (x : Rat) : Prop :=
  ∃ n e : Int, x = scaled n e ∧ n.natAbs < 2 ^ F.digits ∧ F.low ≤ e ∧ e ≤ F.high

/-- All this file asks of a machine's rounding for exact results: a number that the
    format holds comes back unchanged. Every direction of rounding does that, so
    does a wider format, and so does a machine that turns subnormals to zero. -/
def Format.Keeps (F : Format) (x r : Rat) : Prop := F.Holds x → r = x

/-- The number beside each cell listed is the right one, and the only one that the
    kernel's calculation of the cell returns when it is regrouped in any way and
    rounded in any way that keeps the numbers of `F`. -/
def Kernel.GivesInAnyOrder (F : Format) (k : Kernel) (sizes : Env) (literals : Literals)
    (inputs : List Input) (results : List (Cell × Rat)) : Prop :=
  ∀ p ∈ results, ∃ c,
    k.code.exec (written literals) sizes (start .number inputs) p.1 = some c ∧
    c.value = p.2 ∧
    ∀ c', Regroups c c' → ∀ r, Returns F.Keeps c' r → r = p.2

end Loopty
