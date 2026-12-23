/-!
What a kernel means.

This file holds only definitions, and they are the ones a reader has to agree
with. `Reorder.lean` proves the theorems about them. A kernel is a program of
loops over integers, guards and assignments. Running it is a function from
memory to memory. The values in memory have an abstract type, and the operations
on them are not interpreted, so nothing here says how numbers are rounded.
-/

namespace Loopty

/-! ## Index arithmetic -/

/-- The values of the integer variables: the sizes first, then one value for each
    enclosing loop, outermost first. -/
abbrev Env := List Int

/-- An integer expression in the sizes and the loop variables. No array is read
    here, so a subscript that depends on data cannot be written. -/
inductive Ix where
  | var (k : Nat)
  | const (c : Int)
  | add (a b : Ix)
  | mul (c : Int) (a : Ix)
  /-- The quotient by a positive literal, rounded down. -/
  | div (a : Ix) (d : Nat)
  /-- The remainder of that quotient, never negative. -/
  | mod (a : Ix) (d : Nat)
  | min (a b : Ix)
  | max (a b : Ix)
  deriving Repr

def Ix.eval (e : Env) : Ix → Int
  | var k => e.getD k 0
  | const c => c
  | add a b => a.eval e + b.eval e
  | mul c a => c * a.eval e
  | div a d => a.eval e / (d : Int)
  | mod a d => a.eval e % (d : Int)
  | min a b => Min.min (a.eval e) (b.eval e)
  | max a b => Max.max (a.eval e) (b.eval e)

/-- A condition on the sizes and the loop variables. -/
inductive Cond where
  | le (a b : Ix)
  | eq (a b : Ix)
  | and (p q : Cond)
  | or (p q : Cond)
  | not (p : Cond)
  deriving Repr

def Cond.eval (e : Env) : Cond → Bool
  | le a b => decide (a.eval e ≤ b.eval e)
  | eq a b => decide (a.eval e = b.eval e)
  | and p q => p.eval e && q.eval e
  | or p q => p.eval e || q.eval e
  | not p => !p.eval e

/-! ## Values and memory -/

/-- One element of one array. Arrays of different names never overlap. -/
structure Cell where
  array : String
  index : List Int
  deriving DecidableEq, Repr

/-- Memory gives every cell a value. It has no bounds: that accesses stay in
    bounds is a separate claim. -/
abbrev Mem (V : Type) := Cell → V

/-- The value a statement computes, over the reads `R` and the indices `I`.
    Operations are names. Two expressions are equal when they are the same tree. -/
inductive Expr (R I : Type) where
  | read (r : R)
  /-- An integer used as a value. -/
  | index (i : I)
  /-- A literal, by its text. -/
  | lit (text : String)
  | un (op : String) (a : Expr R I)
  | bin (op : String) (a b : Expr R I)
  | tern (op : String) (a b c : Expr R I)
  deriving DecidableEq, Repr

/-- A meaning for the operations. Every theorem holds for all of them, among them
    floating-point arithmetic with any fixed rounding. -/
structure Interp (V : Type) where
  index : Int → V
  lit : String → V
  un : String → V → V
  bin : String → V → V → V
  tern : String → V → V → V → V
  /-- What the named array keeps of a value, such as its nearest `float32`. -/
  store : String → V → V

def Expr.eval {V : Type} (I : Interp V) (m : Mem V) : Expr Cell Int → V
  | read c => m c
  | index i => I.index i
  | lit t => I.lit t
  | un op a => I.un op (a.eval I m)
  | bin op a b => I.bin op (a.eval I m) (b.eval I m)
  | tern op a b c => I.tern op (a.eval I m) (b.eval I m) (c.eval I m)

/-- The cells an expression reads. Both branches of a choice count as read. -/
def Expr.reads {R I : Type} : Expr R I → List R
  | read c => [c]
  | index _ | lit _ => []
  | un _ a => a.reads
  | bin _ a b => a.reads ++ b.reads
  | tern _ a b c => a.reads ++ b.reads ++ c.reads

def Expr.map {R I R' I' : Type} (f : R → R') (g : I → I') : Expr R I → Expr R' I'
  | read r => read (f r)
  | index i => index (g i)
  | lit t => lit t
  | un op a => un op (a.map f g)
  | bin op a b => bin op (a.map f g) (b.map f g)
  | tern op a b c => tern op (a.map f g) (b.map f g) (c.map f g)

/-! ## Programs -/

structure Access where
  array : String
  index : List Ix
  deriving Repr

def Access.eval (e : Env) (a : Access) : Cell := ⟨a.array, a.index.map (·.eval e)⟩

/-- `write := value`. The label and the point name the instance, so that a checker
    can pair the instances of two programs. They do not change what runs. -/
structure Stmt where
  label : Nat
  point : List Ix
  value : Expr Access Ix
  write : Access
  deriving Repr

/-- One run of one statement, with every subscript worked out. -/
structure Event where
  label : Nat
  point : List Int
  write : Cell
  value : Expr Cell Int
  deriving DecidableEq, Repr

def Stmt.event (e : Env) (s : Stmt) : Event :=
  ⟨s.label, s.point.map (·.eval e), s.write.eval e, s.value.map (·.eval e) (·.eval e)⟩

/-- An instance makes all its reads, then its one write. -/
def Event.run {V : Type} (I : Interp V) (x : Event) (m : Mem V) : Mem V :=
  fun c => if c = x.write then I.store x.write.array (x.value.eval I m) else m c

inductive Code where
  | skip
  | seq (a b : Code)
  /-- The variable takes the values `lo, lo + 1, ..., hi - 1`. With `parallel`,
      nothing orders two iterations. What follows the loop in a sequence waits for
      all of them. -/
  | loop (parallel : Bool) (lo hi : Ix) (body : Code)
  | guard (c : Cond) (body : Code)
  | assign (s : Stmt)
  deriving Repr

/-- The integers `lo ≤ i < hi`, in increasing order. -/
def span (lo hi : Int) : List Int :=
  (List.range (hi - lo).toNat).map fun k => lo + Int.ofNat k

/-- Running a program one instance after another, as it is written. -/
def Code.exec {V : Type} (I : Interp V) : Code → Env → Mem V → Mem V
  | skip, _, m => m
  | seq a b, e, m => b.exec I e (a.exec I e m)
  | loop _ lo hi body, e, m =>
      (span (lo.eval e) (hi.eval e)).foldl (fun m i => body.exec I (e ++ [i]) m) m
  | guard c body, e, m => if c.eval e then body.exec I e m else m
  | assign s, e, m => (s.event e).run I m

/-! ## Running in parallel -/

/-- Where an instance sits in one sequence or one loop. `par` is a parallel loop. -/
inductive Step where
  | seq (k : Int)
  | par (k : Int)
  deriving DecidableEq, Repr

/-- One step for each sequence and each loop around an instance, outermost first. -/
abbrev Time := List Step

/-- The order a program promises. Two instances are compared where their times
    first differ. In a sequence or an ordinary loop the earlier one comes first. In
    a parallel loop neither does. -/
def before : Time → Time → Bool
  | .seq a :: s, .seq b :: t => decide (a < b) || (decide (a = b) && before s t)
  | .par a :: s, .par b :: t => decide (a = b) && before s t
  | _, _ => false

/-- Every instance of a program with its time, in the order `exec` runs them. -/
def Code.trace : Code → Env → List (Time × Event)
  | skip, _ => []
  | seq a b, e =>
      (a.trace e).map (fun p => (.seq 0 :: p.1, p.2)) ++
      (b.trace e).map (fun p => (.seq 1 :: p.1, p.2))
  | loop parallel lo hi body, e =>
      (span (lo.eval e) (hi.eval e)).flatMap fun i =>
        (body.trace (e ++ [i])).map fun p =>
          ((if parallel then .par i else .seq i) :: p.1, p.2)
  | guard c body, e => if c.eval e then body.trace e else []
  | assign s, e => [([], s.event e)]

/-- Running instances in the order of a list. -/
def runAll {V : Type} (I : Interp V) (l : List (Time × Event)) (m : Mem V) : Mem V :=
  l.foldl (fun m p => p.2.run I m) m

/-- One way a machine may run a program: every instance once, in an order that
    never contradicts `before`. A program with parallel loops has many. -/
structure Linearisation (code : Code) (e : Env) (l : List (Time × Event)) : Prop where
  perm : l.Perm (code.trace e)
  order : l.Pairwise fun p q => before q.1 p.1 = false

/-! ## Kernels -/

/-- A program with the names of its scratch arrays, which no caller sees. -/
structure Kernel where
  scratch : List String
  code : Code
  deriving Repr

/-- Equal in every cell a caller sees. -/
def Kernel.Agree {V : Type} (k : Kernel) (m m' : Mem V) : Prop :=
  ∀ c : Cell, c.array ∉ k.scratch → m c = m' c

end Loopty
