import Kernels
import Reorder

/-!
Reorderings the checker accepts, and wrong ones it refuses. The sources in
`Kernels.lean` are written by loopty. Lean's kernel evaluates `check` itself, so
no compiled code is trusted.
-/

namespace Loopty.Examples

open Kernels

instance : Coe Int Ix := ⟨.const⟩
instance (n : Nat) : OfNat Ix n := ⟨.const n⟩
instance : Add Ix := ⟨.add⟩
instance : Sub Ix := ⟨fun a b => .add a (.mul (-1) b)⟩

/-! ## Ways to spoil a program -/

def edit (f : Stmt → Code) : Code → Code
  | .skip => .skip
  | .seq a b => .seq (edit f a) (edit f b)
  | .loop p lo hi body => .loop p lo hi (edit f body)
  | .guard c body => .guard c (edit f body)
  | .assign s => f s

/-- The program without one statement. -/
def without (k : Kernel) (label : Nat) : Kernel :=
  { k with code := edit (fun s => if s.label = label then .skip else .assign s) k.code }

/-- The program with every read of one array one further along its last axis. -/
def shifted (k : Kernel) (array : String) : Kernel :=
  let last : List Ix → List Ix := fun l => l.dropLast ++ l.getLast?.toList.map (· + 1)
  let move : Access → Access := fun a => if a.array = array then ⟨array, last a.index⟩ else a
  { k with code := edit (fun s => .assign { s with value := s.value.map move id }) k.code }

/-- The program with every loop parallel. -/
def unordered (k : Kernel) : Kernel :=
  let rec go : Code → Code
    | .seq a b => .seq (go a) (go b)
    | .loop _ lo hi body => .loop true lo hi (go body)
    | .guard c body => .guard c (go body)
    | c => c
  { k with code := go k.code }

/-- The same instances, whatever their order. -/
def sameInstances (source target : Kernel) (e : Env) : Bool :=
  let xs := (source.code.trace e).map (·.2)
  let ys := (target.code.trace e).map (·.2)
  xs.all ys.contains && ys.all xs.contains

/-- The instances match, and only their order is wrong. -/
def wrongOrder (source target : Kernel) (e : Env) : Bool :=
  sameInstances source target e && !check source target e

/-! ## A matrix times a vector

The source finishes one row before the next. The target runs the columns in
order, and all the rows of one column in parallel. -/

section
def m : Ix := .var 0
def n : Ix := .var 1
/-- The accumulator of row `i`. -/
def total (i : Ix) : Access := ⟨"S0.sum0", [i]⟩
def clear (i : Ix) : Code := .assign ⟨0, [i], .index 0, total i⟩
def store (i : Ix) : Code := .assign ⟨2, [i], .read (total i), ⟨"y", [i]⟩⟩
def update (i j : Ix) : Code :=
  .assign ⟨1, [i, j],
    .bin "+" (.read (total i)) (.bin "*" (.read ⟨"A", [i, j]⟩) (.read ⟨"x", [j]⟩)),
    total i⟩

/-- The columns run in the order `column` gives. -/
def byColumns (column : Ix → Ix) : Kernel where
  scratch := ["S0.sum0"]
  code :=
    .seq (.loop true 0 m (clear (.var 2))) <|
    .seq (.loop false 0 n (.loop true 0 m (update (.var 3) (column (.var 2))))) <|
    .loop true 0 m (store (.var 2))
end

theorem matvec_accepted : check matvec (byColumns id) [3, 4] = true := by decide +kernel

-- The last column first: the terms of each sum are added in another order.
example : wrongOrder matvec (byColumns (n - 1 - ·)) [3, 4] = true := by decide +kernel
example : check matvec (without (byColumns id) 0) [3, 4] = false := by decide +kernel
example : check matvec (shifted (byColumns id) "x") [3, 4] = false := by decide +kernel

/-! ## A stencil in time

Along `w = i + skew * s` the steps `s` of one `w` may run in parallel when the
skew is 2. With skew 0 the read of the right-hand neighbour comes too early. -/

def skewed (skew : Int) (parallel : Bool) : Kernel where
  scratch := []
  code :=
    let n : Ix := .var 0
    let t : Ix := .var 1
    let w : Ix := .var 2
    let s : Ix := .var 3
    let i : Ix := w - .mul skew s
    .loop false 0 (n + .mul skew t) <| .loop parallel 1 t <|
      .guard (.and (.le 1 i) (.le (i + 2) n)) <|
      .assign ⟨0, [s, i],
        .bin "+" (.read ⟨"u", [s - 1, i - 1]⟩) (.read ⟨"u", [s - 1, i + 1]⟩), ⟨"u", [s, i]⟩⟩

theorem waves_accepted : check waves (skewed 2 true) [6, 4] = true := by decide +kernel
example : check waves (skewed 1 false) [6, 4] = true := by decide +kernel

example : wrongOrder waves (skewed 0 false) [6, 4] = true := by decide +kernel
example : wrongOrder waves (skewed 1 true) [6, 4] = true := by decide +kernel
example : check waves (without (skewed 2 true) 0) [6, 4] = false := by decide +kernel
example : check waves (shifted (skewed 2 true) "u") [6, 4] = false := by decide +kernel

/-! ## A triangle with an overwritten scratch row

The two loops over `j` become one parallel loop. The loop over `i` has to stay in
order, since every `i` fills the same row. -/

def fused (writeFirst rowsInParallel : Bool) : Kernel where
  scratch := ["row"]
  code :=
    let i : Ix := .var 1
    let j : Ix := .var 2
    let fill : Code := .assign ⟨0, [i, j],
      .bin "*" (.index 2) (.read ⟨"a", [i, j]⟩), ⟨"row", [j]⟩⟩
    let use : Code := .assign ⟨1, [i, j],
      .bin "-" (.read ⟨"row", [j]⟩) (.read ⟨"a", [j, i]⟩), ⟨"b", [i, j]⟩⟩
    .loop rowsInParallel 0 (.var 0) <| .loop true 0 (i + 1) <|
      if writeFirst then .seq fill use else .seq use fill

theorem triangle_accepted : check triangle (fused true false) [4] = true := by decide +kernel

example : wrongOrder triangle (fused false false) [4] = true := by decide +kernel
example : wrongOrder triangle (fused true true) [4] = true := by decide +kernel
example : check triangle (without (fused true false) 1) [4] = false := by decide +kernel
example : check triangle (shifted (fused true false) "row") [4] = false := by decide +kernel

/-! ## The Taylor reconstruction, as loopty schedules it

`diagonal` is read from the lowered kernel, at the order the example uses. -/

theorem taylor_accepted : check taylor diagonal [6] = true := by decide +kernel

example : wrongOrder taylor (unordered diagonal) [6] = true := by decide +kernel
example : check taylor (without diagonal 1) [6] = false := by decide +kernel
example : check taylor (shifted diagonal "R") [6] = false := by decide +kernel

/-- What acceptance gives: whatever the operations mean, and whatever order the
    diagonals run in, the memory a caller sees is the same. -/
theorem taylor_same {V : Type} (I : Interp V) (m : Mem V) (l : List (Time × Event))
    (hl : Linearisation diagonal.code [6] l) :
    taylor.Agree (runAll I l m) (taylor.code.exec I [6] m) :=
  check_sound taylor_accepted I hl fun _ _ => rfl

/-! ## Small sizes, where loops are empty -/

example : check matvec (byColumns id) [0, 2] = true := by decide +kernel
example : check matvec (byColumns id) [2, 0] = true := by decide +kernel
example : check waves (skewed 2 true) [0, 0] = true := by decide +kernel
example : check triangle (fused true false) [0] = true := by decide +kernel
example : check triangle (fused true false) [1] = true := by decide +kernel

/-! ## Every size at once

`check` works at one size. `Legal` can also be proved with the sizes left open:
its conditions are linear facts, which `omega` proves. -/

@[simp] theorem eval_add (e : Env) (a b : Ix) : (a + b).eval e = a.eval e + b.eval e := rfl

@[simp] theorem eval_sub (e : Env) (a b : Ix) : (a - b).eval e = a.eval e - b.eval e := by
  show a.eval e + -1 * b.eval e = _
  omega

@[simp] theorem eval_ofNat (e : Env) (k : Nat) : (OfNat.ofNat k : Ix).eval e = k := rfl

/-- The instance of `waves` at step `s` and position `i`. -/
def wave (s i : Int) : Event :=
  ⟨0, [s, i], ⟨"u", [s, i]⟩,
    .bin "+" (.read ⟨"u", [s - 1, i - 1]⟩) (.read ⟨"u", [s - 1, i + 1]⟩)⟩

theorem mem_waves {n t : Int} {p : Time × Event} :
    p ∈ waves.code.trace [n, t] ↔ ∃ s i, (1 ≤ s ∧ s < t ∧ 1 ≤ i ∧ i + 2 ≤ n) ∧
      p = ([.seq s, .seq i], wave s i) := by
  simp only [waves, Code.trace, List.mem_flatMap, List.mem_map, mem_span]
  constructor
  · rintro ⟨s, hs, _, ⟨i, hi, _, hq, rfl⟩, rfl⟩
    split at hq
    · rename_i hg
      simp [Cond.eval, Ix.eval] at hg hs hi
      simp only [List.mem_singleton] at hq
      subst hq
      exact ⟨s, i, by omega, by
        simp [Stmt.event, Access.eval, Expr.map, Ix.eval, wave, Int.sub_eq_add_neg]⟩
    · simp at hq
  · rintro ⟨s, i, h, rfl⟩
    refine ⟨s, by simp [Ix.eval]; omega, _, ⟨i, by simp [Ix.eval]; omega, ([], _), ?_, rfl⟩, rfl⟩
    split
    · simp [Stmt.event, Access.eval, Expr.map, Ix.eval, Int.sub_eq_add_neg]
    · rename_i hg
      exact absurd (by simp [Cond.eval, Ix.eval]; omega) hg

theorem mem_skewed {n t : Int} {p : Time × Event} :
    p ∈ (skewed 2 true).code.trace [n, t] ↔ ∃ s i, (1 ≤ s ∧ s < t ∧ 1 ≤ i ∧ i + 2 ≤ n) ∧
      p = ([.seq (i + 2 * s), .par s], wave s i) := by
  simp only [skewed, Code.trace, List.mem_flatMap, List.mem_map, mem_span]
  constructor
  · rintro ⟨w, hw, _, ⟨s, hs, _, hq, rfl⟩, rfl⟩
    split at hq
    · rename_i hg
      simp [Cond.eval, Ix.eval] at hg hs hw
      simp only [List.mem_singleton] at hq
      subst hq
      exact ⟨s, w - 2 * s, by omega, by
        simp [Stmt.event, Access.eval, Expr.map, Ix.eval, wave] <;> omega⟩
    · simp at hq
  · rintro ⟨s, i, h, rfl⟩
    refine ⟨i + 2 * s, by simp [Ix.eval]; omega, _, ⟨s, by simp [Ix.eval]; omega, ([], _), ?_, rfl⟩,
      rfl⟩
    split
    · simp [Stmt.event, Access.eval, Expr.map, Ix.eval] <;> omega
    · rename_i hg
      exact absurd (by simp [Cond.eval, Ix.eval]; omega) hg

/-- The skewed stencil is a legal reordering for every `n` and every `t`. -/
theorem waves_legal (n t : Int) : Legal waves.code (skewed 2 true).code [n, t] := by
  have differ : ∀ {s i s' i' : Int}, wave s i = wave s' i' → s = s' ∧ i = i' := by
    intro s i s' i' h
    simp [wave] at h
    omega
  refine ⟨Code.trace_nodup ?_, Code.trace_nodup ?_, fun x => ?_, ?_⟩
  · simp only [mem_waves]
    rintro _ ⟨s, i, h, rfl⟩ _ ⟨s', i', h', rfl⟩ hlt he
    obtain ⟨rfl, rfl⟩ := differ he
    simp [earlier, Step.value] at hlt
  · simp only [mem_skewed]
    rintro _ ⟨s, i, h, rfl⟩ _ ⟨s', i', h', rfl⟩ hlt he
    obtain ⟨rfl, rfl⟩ := differ he
    simp [earlier, Step.value] at hlt
  · simp only [List.mem_map, mem_waves, mem_skewed]
    constructor
    · rintro ⟨_, ⟨s, i, h, rfl⟩, rfl⟩
      exact ⟨_, ⟨s, i, h, rfl⟩, rfl⟩
    · rintro ⟨_, ⟨s, i, h, rfl⟩, rfl⟩
      exact ⟨_, ⟨s, i, h, rfl⟩, rfl⟩
  · simp only [mem_waves, mem_skewed]
    rintro _ ⟨s, i, h, rfl⟩ _ ⟨s', i', h', rfl⟩ hlt hc _ ⟨r, j, _, rfl⟩ _ ⟨r', j', _, rfl⟩ e e'
    obtain ⟨rfl, rfl⟩ := differ e
    obtain ⟨rfl, rfl⟩ := differ e'
    simp only [earlier_cons, earlier_nil, Step.value, Bool.false_eq_true, and_false,
      or_false] at hlt
    simp [Conflict, wave, Expr.reads] at hc
    simp [before]
    omega

end Loopty.Examples
