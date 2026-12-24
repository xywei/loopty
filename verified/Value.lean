import Program

/-!
The right value of a kernel: its program, run on fractions.

This file holds only definitions. `Program.lean` gives a kernel its meaning for
any choice of the operations, and here they are the exact ones of arithmetic. No
step rounds. A value that has no meaning here, such as `1 / 0`, `sqrt 2` or a
cell read before it is written, is `none`, and so is all that is made from it.
-/

namespace Loopty

/-- The number `n * 2 ^ e`. Every finite floating-point number is one of these. -/
def scaled (n e : Int) : Rat := n * 2 ^ e

/-- An array a caller passes. Entry `k`, counted row by row, is
    `scaled entries[k] step`. A scalar has the shape `[]`. -/
structure Input where
  name : String
  shape : List Nat
  step : Int
  entries : List Int

/-- The subscripts of an array of this shape, row by row. -/
def subscripts : List Nat → List (List Int)
  | [] => [[]]
  | n :: shape => (List.range n).flatMap fun i => (subscripts shape).map (Int.ofNat i :: ·)

def Input.cells {V : Type} (make : Int → Int → V) (a : Input) : List (Cell × V) :=
  ((subscripts a.shape).zip a.entries).map fun p => (⟨a.name, p.1⟩, make p.2 a.step)

/-- The memory when the kernel starts: the arrays passed, and nothing else. -/
def start {V : Type} (make : Int → Int → V) (inputs : List Input) : Mem (Option V) :=
  (inputs.flatMap (·.cells make)).foldl
    (fun m p c => if c = p.1 then some p.2 else m c) fun _ => none

/-- The value of each literal in the program, by its text. -/
abbrev Literals := List (String × Int × Int)

def truth (p : Bool) : Rat := if p then 1 else 0

/-- The operations, exact. -/
def exact (literals : Literals) : Interp (Option Rat) where
  index i := some i
  lit text := (literals.lookup text).map fun v => scaled v.1 v.2
  un op a := a.bind fun a =>
    if op = "-" then some (-a) else
    if op = "abs" then some (if a < 0 then -a else a) else none
  bin op a b :=
    if op = "cast" then a else a.bind fun a => b.bind fun b =>
    if op = "+" then some (a + b) else
    if op = "*" then some (a * b) else
    if op = "-" then some (a - b) else
    if op = "/" then (if b = 0 then none else some (a / b)) else
    if op = "**" then
      (if b.den = 1 ∧ 0 ≤ b.num then some (a ^ b.num.toNat) else none) else
    if op = "min" ∨ op = "fmin" then some (if a ≤ b then a else b) else
    if op = "max" ∨ op = "fmax" then some (if a ≤ b then b else a) else
    if op = "<" then some (truth (a < b)) else
    if op = "<=" then some (truth (a ≤ b)) else
    if op = ">" then some (truth (b < a)) else
    if op = ">=" then some (truth (b ≤ a)) else
    if op = "==" then some (truth (a = b)) else
    if op = "!=" then some (truth (a ≠ b)) else none
  tern op a b c := if op = "?:" then a.bind fun a => if a = 0 then c else b else none
  store _ v := v

/-- After the kernel has run on these inputs, each cell listed holds the number
    beside it. -/
def Kernel.Gives (k : Kernel) (sizes : Env) (literals : Literals) (inputs : List Input)
    (results : List (Cell × Rat)) : Prop :=
  ∀ p ∈ results, k.code.exec (exact literals) sizes (start scaled inputs) p.1 = some p.2

end Loopty
