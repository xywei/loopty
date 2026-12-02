import Std

namespace Loopty

/-- The two coordinates are logical iteration indices shared by both artifacts. -/
structure Point where
  a : Int
  b : Int
  deriving DecidableEq, Repr

structure Affine where
  a : Int
  b : Int
  offset : Int
  deriving Repr

def Affine.atPoint (f : Affine) (p : Point) := f.a * p.a + f.b * p.b + f.offset

inductive Buffer where | input | output
  deriving DecidableEq, Repr

structure Address where
  buffer : Buffer
  row : Affine
  col : Affine

/-- One read, optional sign change, and one ordinary store. Guards are conjoined
    affine expressions required to be nonnegative. -/
structure Store where
  guards : List Affine
  read : Address
  negate : Bool
  write : Address

structure Artifact where
  rows : Nat
  cols : Nat
  logicalRow : Affine
  logicalCol : Affine
  stores : List Store

structure Instance where
  point : Point
  statement : Nat
  read : Buffer × Int × Int
  negate : Bool
  write : Buffer × Int × Int
  deriving DecidableEq, Repr

def Address.resolve (x : Address) (p : Point) :=
  (x.buffer, x.row.atPoint p, x.col.atPoint p)

def Artifact.instances (k : Artifact) : List Instance :=
  (List.range k.rows).flatMap fun a =>
    (List.range k.cols).flatMap fun b =>
      let p := Point.mk (Int.ofNat a) (Int.ofNat b)
      k.stores.zipIdx.filterMap fun (s, i) =>
        if s.guards.all (fun g => g.atPoint p ≥ 0) then
          some ⟨⟨k.logicalRow.atPoint p, k.logicalCol.atPoint p⟩, i, s.read.resolve p, s.negate, s.write.resolve p⟩
        else none

structure Schedule where
  parallel : Affine
  sequential : Affine

def conflicts (x y : Instance) : Prop :=
  x.write = y.read ∨ x.read = y.write ∨ x.write = y.write

instance (x y : Instance) : Decidable (conflicts x y) := by unfold conflicts; infer_instance

/-- Different lanes have no synchronization. Within a lane, time increases.
    Equal times have no implicit tie-breaker. -/
def ordered (s : Schedule) (x y : Instance) : Prop :=
  s.parallel.atPoint x.point = s.parallel.atPoint y.point ∧
  s.sequential.atPoint x.point < s.sequential.atPoint y.point

instance (s : Schedule) (x y : Instance) : Decidable (ordered s x y) := by
  unfold ordered; infer_instance

def preservesOrder (s : Schedule) : List Instance → Bool
  | [] => true
  | x :: xs => (xs.all fun y => decide (conflicts x y → ordered s x y)) &&
      preservesOrder s xs

/-- The declarative judgment quantifies over every source-ordered conflicting pair. -/
def Legal (s : Schedule) (xs : List Instance) : Prop :=
  xs.Pairwise fun x y => conflicts x y → ordered s x y

theorem preservesOrder_sound (s : Schedule) (xs : List Instance)
    (h : preservesOrder s xs = true) : Legal s xs := by
  induction xs with
  | nil => exact .nil
  | cons x xs ih =>
    obtain ⟨head, tail⟩ := Bool.and_eq_true_iff.mp h
    exact .cons (fun y hy => of_decide_eq_true (List.all_eq_true.mp head y hy)) (ih tail)

def check (source target : Artifact) (s : Schedule) : Bool :=
  let xs := source.instances
  let ys := target.instances
  decide (xs.map (fun x => (x.point, x.statement))).Nodup &&
    decide (ys.map (fun y => (y.point, y.statement))).Nodup &&
    (xs.all (fun x => ys.contains x) && ys.all (fun y => xs.contains y)) &&
    preservesOrder s xs

/-- Membership includes both resolved accesses and the operation. The checker also requires
    each logical instance identifier to occur at most once in each artifact. -/
theorem check_sound (source target : Artifact) (s : Schedule)
    (h : check source target s = true) :
    (∀ x, x ∈ source.instances ↔ x ∈ target.instances) ∧ Legal s source.instances := by
  obtain ⟨both, order⟩ := Bool.and_eq_true_iff.mp h
  obtain ⟨_, membership⟩ := Bool.and_eq_true_iff.mp both
  obtain ⟨forward, backward⟩ := Bool.and_eq_true_iff.mp membership
  exact ⟨fun x => ⟨fun hx => List.contains_iff_mem.mp (List.all_eq_true.mp forward x hx),
    fun hx => List.contains_iff_mem.mp (List.all_eq_true.mp backward x hx)⟩,
    preservesOrder_sound s source.instances order⟩

end Loopty
