import Value

/-!
The standard model of floating-point arithmetic, and what a compiled calculation
may return under it.

The model in plain words. A number format holds the numbers `n * 2 ^ e` where `n` has
at most `p` binary digits. Each `+`, `-`, `*`, `/` and square root returns such a
number, and it differs from the exact result of that step by at most the part
`2 ^ (-p)` of it. If the exact result is a number of the format, it comes back
unchanged. This is true for rounding to the nearest number as long as nothing
overflows or gets smaller than the smallest normal number. The model has no bound on
the exponent `e`, so it does not see either of them.

The compiler may change the order and the grouping of sums and products, start parts
of a sum from zero, move signs, and fuse a product into the sum that follows. It may
not take out common factors, or replace `x / y` by `x * (1 / y)`, or replace a
function by an approximation. This is less than `-ffast-math` allows.

This file holds only definitions. `Within.lean` proves the error bounds.
-/

namespace Loopty

/-! ## Rounding -/

/-- The number `x` has at most `p` binary digits. -/
def Representable (p : Nat) (x : Rat) : Prop := ∃ n e : Int, x = scaled n e ∧ n.natAbs < 2 ^ p

/-- The part of a number that one rounding may change: `2 ^ (-24)` for `float32`. -/
def unit (p : Nat) : Rat := 1 / (2 ^ p : Nat)

/-- A step with the exact result `x` may return `r`. -/
structure Rounded (p : Nat) (x r : Rat) : Prop where
  near : (r - x).abs ≤ unit p * x.abs
  holds : Representable p r
  keeps : Representable p x → r = x

/-- A square root of `x` may return `r`: it is `s * (1 + d)`, where `s * s = x` and `d`
    is at most `unit p` in size. The root `s` need not be a fraction, so this is said
    with squares. -/
structure RoundedRoot (p : Nat) (x r : Rat) : Prop where
  low : (1 - unit p) * (1 - unit p) * x ≤ r * r
  high : r * r ≤ (1 + unit p) * (1 + unit p) * x
  nonneg : 0 ≤ r
  holds : Representable p r

/-! ## Calculations -/

/-- A calculation as the kernel writes it. -/
inductive Work where
  /-- The number `scaled n e`: an input or a literal. -/
  | number (n e : Int)
  | neg (a : Work)
  | add (a b : Work)
  | mul (a b : Work)
  | div (a b : Work)
  | sqrt (a : Work)
  deriving Repr

/-- What a compiler may make of it. -/
inductive Reorders : Work → Work → Prop
  | refl (a) : Reorders a a
  | trans {a b c} : Reorders a b → Reorders b c → Reorders a c
  -- inside a larger calculation
  | in_neg {a a'} : Reorders a a' → Reorders (.neg a) (.neg a')
  | in_add {a a' b b'} : Reorders a a' → Reorders b b' → Reorders (.add a b) (.add a' b')
  | in_mul {a a' b b'} : Reorders a a' → Reorders b b' → Reorders (.mul a b) (.mul a' b')
  | in_div {a a' b b'} : Reorders a a' → Reorders b b' → Reorders (.div a b) (.div a' b')
  | in_sqrt {a a'} : Reorders a a' → Reorders (.sqrt a) (.sqrt a')
  -- the order of sums and products
  | add_comm (a b) : Reorders (.add a b) (.add b a)
  | add_assoc (a b c) : Reorders (.add (.add a b) c) (.add a (.add b c))
  | add_assoc' (a b c) : Reorders (.add a (.add b c)) (.add (.add a b) c)
  | mul_comm (a b) : Reorders (.mul a b) (.mul b a)
  | mul_assoc (a b c) : Reorders (.mul (.mul a b) c) (.mul a (.mul b c))
  | mul_assoc' (a b c) : Reorders (.mul a (.mul b c)) (.mul (.mul a b) c)
  -- the start of a sum or a product, and of each lane of one
  | zero (a e) : Reorders a (.add a (.number 0 e))
  | zero' (a e) : Reorders (.add a (.number 0 e)) a
  | one (a) : Reorders a (.mul a (.number 1 0))
  | one' (a) : Reorders (.mul a (.number 1 0)) a
  -- signs
  | neg_neg (a) : Reorders (.neg (.neg a)) a
  | neg_neg' (a) : Reorders a (.neg (.neg a))
  | neg_add (a b) : Reorders (.neg (.add a b)) (.add (.neg a) (.neg b))
  | neg_add' (a b) : Reorders (.add (.neg a) (.neg b)) (.neg (.add a b))
  | neg_mul (a b) : Reorders (.neg (.mul a b)) (.mul (.neg a) b)
  | neg_mul' (a b) : Reorders (.mul (.neg a) b) (.neg (.mul a b))

/-- `Runs p c r`: a run of the calculation `c` with `p` binary digits may return `r`. A
    number is rounded when it is read, which changes only a literal with too many
    digits. A product that is added to something may be fused, which leaves out its
    rounding. A change of sign is exact. -/
inductive Runs (p : Nat) : Work → Rat → Prop
  | number {n e r} : Rounded p (scaled n e) r → Runs p (.number n e) r
  | neg {a x} : Runs p a x → Runs p (.neg a) (-x)
  | add {a b x y r} : Runs p a x → Runs p b y → Rounded p (x + y) r → Runs p (.add a b) r
  | mul {a b x y r} : Runs p a x → Runs p b y → Rounded p (x * y) r → Runs p (.mul a b) r
  | fused {a b c x y z r} : Runs p a x → Runs p b y → Runs p c z →
      Rounded p (x * y + z) r → Runs p (.add (.mul a b) c) r
  | div {a b x y r} : Runs p a x → Runs p b y → y ≠ 0 → Rounded p (x / y) r →
      Runs p (.div a b) r
  | sqrt {a x r} : Runs p a x → 0 ≤ x → RoundedRoot p x r → Runs p (.sqrt a) r

/-! ## Kernels -/

/-- What a kernel calculates, in the order the kernel writes. -/
def planned (literals : Literals) : Interp (Option Work) where
  index i := some (.number i 0)
  lit text := (literals.lookup text).map fun v => .number v.1 v.2
  un op a := a.bind fun a =>
    if op = "-" then some (.neg a) else if op = "sqrt" then some (.sqrt a) else none
  bin op a b :=
    if op = "cast" then a else a.bind fun a => b.bind fun b =>
    if op = "+" then some (.add a b) else
    if op = "*" then some (.mul a b) else
    if op = "-" then some (.add a (.neg b)) else
    if op = "/" then some (.div a b) else none
  tern _ _ _ _ := none
  store _ v := v

/-- A cell with the ends of an interval. -/
abbrev Bounds := Cell × Rat × Rat

/-- Every run of the kernel, compiled in any way that `Reorders` allows, leaves in each
    cell listed a number in the interval beside it. -/
def Kernel.GivesWithin (p : Nat) (k : Kernel) (sizes : Env) (literals : Literals)
    (inputs : List Input) (results : List Bounds) : Prop :=
  ∀ q ∈ results, ∃ c,
    k.code.exec (planned literals) sizes (start .number inputs) q.1 = some c ∧
    ∀ c', Reorders c c' → ∀ r, Runs p c' r → q.2.1 ≤ r ∧ r ≤ q.2.2

end Loopty
