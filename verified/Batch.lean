import Certificate

/-!
Batching a kernel along a new axis, for every size and every batch size.

`batch` lifts a kernel over a new axis `0 ≤ b < B`: every array in `widened` gains a
batch coordinate (trailing `A[idx..., b]` or leading `A[b, idx...]`, recorded per array
so reduction accumulators can also use their natural leading lane index), while arrays
not in `widened` are shared read-only inputs.

`BatchCert.obligations` checks with `omega` that:
1. every written array is widened (shared arrays are never written);
2. every instance of `target` belongs to a valid lane `0 ≤ b < B` and executes a
   widened instance of `source` in lane `b`;
3. for every lane `0 ≤ b < B`, every instance of `source` runs exactly once in `target`;
4. conflicting instances within the same lane `b` preserve their order.

`BatchCert.same_memory` proves that for every linearisation `l` of `target`, every
starting memory `m`, and every lane `0 ≤ b < B`, slicing the final memory at lane `b`
equals running `source` on the lane-`b` slice of `m`, and every shared or out-of-range
cell is untouched.
-/

namespace Loopty

/-! ## Widening cells, accesses and events -/

def widenIndex (trailing : Bool) (lane : Int) (idx : List Int) : List Int :=
  if trailing then idx ++ [lane] else lane :: idx

def widenCell (widened : List (String × Bool)) (lane : Int) (c : Cell) : Cell :=
  match widened.lookup c.array with
  | some trailing => ⟨c.array, widenIndex trailing lane c.index⟩
  | none => c

/-- The view of batched memory `m` restricted to lane `lane`. -/
def Mem.slice {V : Type} (widened : List (String × Bool)) (lane : Int)
    (m : Mem V) : Mem V :=
  fun c => m (widenCell widened lane c)

def widenEvent (widened : List (String × Bool)) (lane : Int) (x : Event) : Event :=
  ⟨x.label, lane :: x.point, widenCell widened lane x.write,
    x.value.map (widenCell widened lane) id⟩

def Access.widen (widened : List (String × Bool)) (lane : Ix) (a : Access) : Access :=
  match widened.lookup a.array with
  | some trailing => ⟨a.array, if trailing then a.index ++ [lane] else lane :: a.index⟩
  | none => a

def Stmt.widen (widened : List (String × Bool)) (lane : Ix) (s : Stmt) : Stmt :=
  ⟨s.label, lane :: s.point, s.value.map (Access.widen widened lane) id,
    s.write.widen widened lane⟩

theorem widenIndex_inj {trailing : Bool} {lane : Int} {a b : List Int}
    (h : widenIndex trailing lane a = widenIndex trailing lane b) : a = b := by
  unfold widenIndex at h
  cases trailing <;> simp at h <;> exact h

theorem widenIndex_ne_lane {trailing : Bool} {l₁ l₂ : Int} (hne : l₁ ≠ l₂)
    {a b : List Int} : widenIndex trailing l₁ a ≠ widenIndex trailing l₂ b := by
  unfold widenIndex
  cases trailing with
  | false =>
    intro h
    simp only [Bool.false_eq_true, ite_false, List.cons.injEq] at h
    exact hne h.1
  | true =>
    intro h
    simp only [ite_true] at h
    have hr := congrArg List.reverse h
    simp only [List.reverse_append, List.reverse_cons, List.reverse_nil, List.nil_append,
      List.cons_append, List.cons.injEq] at hr
    exact hne hr.1

theorem widenCell_array (widened : List (String × Bool)) (lane : Int) (c : Cell) :
    (widenCell widened lane c).array = c.array := by
  unfold widenCell
  cases widened.lookup c.array <;> rfl

theorem widenCell_inj {widened : List (String × Bool)} {lane : Int} {a b : Cell}
    (h : widenCell widened lane a = widenCell widened lane b) : a = b := by
  have harr : a.array = b.array := by
    have := congrArg Cell.array h
    rwa [widenCell_array, widenCell_array] at this
  unfold widenCell at h
  rw [harr] at h
  cases hl : widened.lookup b.array with
  | none =>
    simp only [hl] at h
    cases a; cases b
    simp only [Cell.mk.injEq] at h ⊢
    exact ⟨harr, h.2⟩
  | some trailing =>
    simp only [hl] at h
    cases a; cases b
    simp only [Cell.mk.injEq] at h ⊢
    exact ⟨harr, widenIndex_inj h.2⟩

theorem widenCell_ne_lane {widened : List (String × Bool)} {l₁ l₂ : Int}
    (hne : l₁ ≠ l₂) {a b : Cell} (ha : (widened.lookup a.array).isSome = true) :
    widenCell widened l₁ a ≠ widenCell widened l₂ b := by
  intro h
  have harr : a.array = b.array := by
    have := congrArg Cell.array h
    rwa [widenCell_array, widenCell_array] at this
  unfold widenCell at h
  rw [harr] at h ha
  cases hl : widened.lookup b.array with
  | none => simp [hl] at ha
  | some trailing =>
    simp only [hl, Cell.mk.injEq] at h
    exact widenIndex_ne_lane hne h.2

theorem Access.eval_widen (widened : List (String × Bool)) (lane : Ix)
    (a : Access) (e : Env) :
    (a.widen widened lane).eval e = widenCell widened (lane.eval e) (a.eval e) := by
  unfold Access.widen widenCell widenIndex Access.eval
  cases widened.lookup a.array with
  | none => rfl
  | some trailing => cases trailing <;> simp

theorem Stmt.event_widen (widened : List (String × Bool)) (lane : Ix)
    (s : Stmt) (e : Env) :
    (s.widen widened lane).event e = widenEvent widened (lane.eval e) (s.event e) := by
  unfold Stmt.widen Stmt.event widenEvent
  simp [Access.eval_widen, Expr.map_map]

theorem Expr.eval_slice {V : Type} (I : Interp V) (widened : List (String × Bool))
    (lane : Int) (m : Mem V) (v : Expr Cell Int) :
    (v.map (widenCell widened lane) id).eval I m = v.eval I (Mem.slice widened lane m) := by
  induction v with
  | read c => rfl
  | index i => rfl
  | lit t => rfl
  | un op a ih => simp [Expr.map, Expr.eval, ih]
  | bin op a b iha ihb => simp [Expr.map, Expr.eval, iha, ihb]
  | tern op a b c iha ihb ihc => simp [Expr.map, Expr.eval, iha, ihb, ihc]

theorem slice_run_same {V : Type} (I : Interp V) (widened : List (String × Bool))
    (lane : Int) (x : Event) (m : Mem V) :
    Mem.slice widened lane ((widenEvent widened lane x).run I m) =
      x.run I (Mem.slice widened lane m) := by
  funext c
  simp only [Mem.slice, widenEvent, Event.run, Expr.eval_slice, widenCell_array]
  by_cases h : c = x.write
  · subst h; simp
  · have hne : widenCell widened lane c ≠ widenCell widened lane x.write :=
      fun heq => h (widenCell_inj heq)
    simp [h, hne]

theorem slice_run_other {V : Type} (I : Interp V) (widened : List (String × Bool))
    {b b' : Int} (hne : b' ≠ b) (x : Event)
    (hw : (widened.lookup x.write.array).isSome = true) (m : Mem V) :
    Mem.slice widened b ((widenEvent widened b' x).run I m) = Mem.slice widened b m := by
  funext c
  simp only [Mem.slice, widenEvent, Event.run]
  have hnc : widenCell widened b c ≠ widenCell widened b' x.write :=
    fun heq => widenCell_ne_lane hne hw heq.symm
  simp [hnc]

theorem widenEvent_inj {widened : List (String × Bool)} {b₁ b₂ : Int}
    {x₁ x₂ : Event}
    (h : widenEvent widened b₁ x₁ = widenEvent widened b₂ x₂) :
    b₁ = b₂ ∧ x₁ = x₂ := by
  unfold widenEvent at h
  simp only [Event.mk.injEq, List.cons.injEq] at h
  obtain ⟨hl, ⟨rfl, hp⟩, hw, hv⟩ := h
  refine ⟨rfl, ?_⟩
  have hw' := widenCell_inj hw
  have hv' : ∀ (a b : Expr Cell Int),
      a.map (widenCell widened b₁) id = b.map (widenCell widened b₁) id → a = b := by
    intro a
    induction a with
    | read c =>
      intro b hb
      cases b with
      | read c' => simp only [Expr.map, Expr.read.injEq] at hb; exact congrArg Expr.read (widenCell_inj hb)
      | _ => simp [Expr.map] at hb
    | index i =>
      intro b hb
      cases b with
      | index j => simp only [Expr.map, Expr.index.injEq] at hb; exact congrArg Expr.index hb
      | _ => simp [Expr.map] at hb
    | lit t =>
      intro b hb
      cases b with
      | lit s => simp only [Expr.map, Expr.lit.injEq] at hb; exact congrArg Expr.lit hb
      | _ => simp [Expr.map] at hb
    | un o a ih =>
      intro b hb
      cases b with
      | un p b' =>
        simp only [Expr.map, Expr.un.injEq] at hb
        rw [hb.1, ih _ hb.2]
      | _ => simp [Expr.map] at hb
    | bin o a c iha ihc =>
      intro b hb
      cases b with
      | bin p a' c' =>
        simp only [Expr.map, Expr.bin.injEq] at hb
        rw [hb.1, iha _ hb.2.1, ihc _ hb.2.2]
      | _ => simp [Expr.map] at hb
    | tern o a c d iha ihc ihd =>
      intro b hb
      cases b with
      | tern p a' c' d' =>
        simp only [Expr.map, Expr.tern.injEq] at hb
        rw [hb.1, iha _ hb.2.1, ihc _ hb.2.2.1, ihd _ hb.2.2.2]
      | _ => simp [Expr.map] at hb
  cases x₁; cases x₂
  simp only [Event.mk.injEq]
  exact ⟨hl, hp, hw', hv' _ _ hv⟩

private theorem slice_runAll_filter {V : Type} (I : Interp V) (widened : List (String × Bool))
    (b : Int) (l : List (Time × Event))
    (decode : Event → Int × Event)
    (hdec : ∀ p ∈ l, p.2 = widenEvent widened (decode p.2).1 (decode p.2).2 ∧
      (widened.lookup (decode p.2).2.write.array).isSome = true)
    (m : Mem V) :
    Mem.slice widened b (runAll I l m) =
      runEvents I
        ((l.filter fun p => decide ((decode p.2).1 = b)).map fun p => (decode p.2).2)
        (Mem.slice widened b m) := by
  induction l generalizing m with
  | nil => rfl
  | cons p l ih =>
    have hp := hdec p List.mem_cons_self
    have hl : ∀ q ∈ l, q.2 = widenEvent widened (decode q.2).1 (decode q.2).2 ∧
        (widened.lookup (decode q.2).2.write.array).isSome = true :=
      fun q hq => hdec q (List.mem_cons_of_mem _ hq)
    change Mem.slice widened b (runAll I l (p.2.run I m)) = _
    generalize hbx : decode p.2 = bx at hp
    by_cases hlane : bx.1 = b
    · simp only [List.filter_cons, hbx, hlane, decide_true, ite_true, List.map_cons]
      change Mem.slice widened b (runAll I l (p.2.run I m)) =
        runEvents I _ (bx.2.run I (Mem.slice widened b m))
      rw [ih hl, hp.1, hlane, slice_run_same]
    · simp only [List.filter_cons, hbx, decide_eq_false hlane, Bool.false_eq_true, ite_false]
      rw [ih hl, hp.1, slice_run_other I widened hlane _ hp.2]

private theorem getLast?_append_singleton (xs : List Int) (z : Int) :
    (xs ++ [z]).getLast? = some z := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    cases xs with
    | nil => rfl
    | cons y ys => exact ih

private theorem untouched_runAll {V : Type} (I : Interp V) (widened : List (String × Bool))
    (B : Int) (l : List (Time × Event))
    (decode : Event → Int × Event)
    (hdec : ∀ p ∈ l, p.2 = widenEvent widened (decode p.2).1 (decode p.2).2 ∧
      (widened.lookup (decode p.2).2.write.array).isSome = true ∧
      0 ≤ (decode p.2).1 ∧ (decode p.2).1 < B)
    (m : Mem V) (cell : Cell)
    (hout : widened.lookup cell.array = none ∨
      ∃ trailing lane, widened.lookup cell.array = some trailing ∧
        (if trailing then cell.index.getLast? else cell.index.head?) = some lane ∧
        (lane < 0 ∨ B ≤ lane)) :
    runAll I l m cell = m cell := by
  induction l generalizing m with
  | nil => rfl
  | cons p l ih =>
    have hp := hdec p List.mem_cons_self
    have hl := fun q hq => hdec q (List.mem_cons_of_mem _ hq)
    change runAll I l (p.2.run I m) cell = m cell
    rw [ih hl]
    generalize hbx : decode p.2 = bx at hp
    have hp1 := hp.1
    rw [hp1]
    simp only [Event.run, widenEvent]
    have hne : cell ≠ widenCell widened bx.1 bx.2.write := by
      intro heq
      have harr : cell.array = bx.2.write.array := by
        have := congrArg Cell.array heq
        rwa [widenCell_array] at this
      unfold widenCell widenIndex at heq
      rcases hout with hnone | ⟨trailing, lane, hsome, hcoord, hbad⟩
      · rw [← harr, hnone] at hp
        simp at hp
      · rw [← harr, hsome] at heq
        have hidx : cell.index = if trailing then bx.2.write.index ++ [bx.1]
            else bx.1 :: bx.2.write.index := congrArg Cell.index heq
        cases trailing with
        | false =>
          simp only [Bool.false_eq_true, ite_false] at hcoord hidx
          rw [hidx] at hcoord
          simp only [List.head?_cons, Option.some.injEq] at hcoord
          omega
        | true =>
          simp only [ite_true] at hcoord hidx
          rw [hidx, getLast?_append_singleton] at hcoord
          simp only [Option.some.injEq] at hcoord
          omega
    simp only [hne, ite_false]

/-! ## The batching certificate -/

/-- The old assignment, lane expression, and old loop values for a statement of `target`. -/
structure BatchOrigin where
  site : Nat
  lane : Ix
  loops : List Ix
  deriving Repr, Inhabited

/-- Certificate that `target` batches `source` over `0 ≤ b < laneCount`, widening `widened`. -/
structure BatchCert where
  /-- Number of sizes in `target`. -/
  newSizes : Nat
  /-- Each size of `source`, expressed in `target`'s sizes. -/
  oldSizeExprs : List Ix
  /-- Batch extent `B`, expressed in `target`'s sizes. -/
  laneCount : Ix
  /-- Assumptions on `target`'s sizes. -/
  given : Cond
  /-- Arrays that gained the batch axis, paired with `trailing` (`true` = last, `false` = first). -/
  widened : List (String × Bool)
  /-- One for each assignment of `target`. -/
  origins : List BatchOrigin
  /-- For each assignment `k` of `source`, where `(lane, oldLoops)` runs in `target`.
      Variables are `[targetSizes..., lane, oldLoops...]`. -/
  images : List (List Image)
  /-- Within a single lane, why conflicting accesses keep their order. -/
  reasons : List Reason
  deriving Repr

namespace BatchCert

variable (c : BatchCert)

def oldSizes : Nat := c.oldSizeExprs.length

def origin (i : Nat) : BatchOrigin := c.origins.getD i default

def old (source : List Site) (i : Nat) : Site := source.getD (c.origin i).site default

/-- Maps `source`'s sizes and loops into `target`'s environment at `p`. -/
def back (i : Nat) (p : Place) : Place := fun k =>
  bif Nat.blt k c.oldSizes then (c.oldSizeExprs.getD k (.const 0)).at p
  else ((c.origin i).loops.getD (k - c.oldSizes) (.const 0)).at p

/-- Maps `source`'s sizes and loops when `target`'s sizes are `0..newSizes-1`,
    lane is `newSizes`, and `source`'s loops start at `newSizes + 1`. -/
def oldAtImage (p : Place) : Place := fun k =>
  bif Nat.blt k c.oldSizes then (c.oldSizeExprs.getD k (.const 0)).at p
  else p (c.newSizes + 1 + (k - c.oldSizes))

def levels (i j : Nat) (array : String) : List Nat :=
  match c.reasons.find? fun r => r.first = i ∧ r.second = j ∧ r.array = array with
  | some r => r.levels
  | none => []

def told (n : Nat) (what : String) : String := what ++ " " ++ toString n

def shapes (source target : Code) (old new : List Site) : List Obligation :=
  plain "a bound, a guard or an assumption uses a loop that is not around it"
    (source.scoped c.oldSizes && target.scoped c.newSizes &&
      c.given.scoped c.newSizes && c.laneCount.scoped c.newSizes &&
      c.oldSizeExprs.all (·.scoped c.newSizes)) ++
  plain "the old statements do not have a label each" (old.map (·.stmt.label)).Nodup ++
  (List.range old.length).flatMap (fun k =>
    plain (told k "the point of old statement is not its loops")
      ((old.getD k default).stmt.point = vars c.oldSizes (old.getD k default).depth) ++
    plain (told k "batch writes to a shared (unwidened) array at old statement")
      ((c.widened.lookup (old.getD k default).stmt.write.array).isSome)) ++
  (List.range new.length).flatMap fun i =>
    plain (told i "there is no origin for new statement")
      ((c.origin i).site < old.length ∧ (c.origin i).loops.length = (c.old old i).depth)

def comesFrom (old : List Site) (t : Site) (i : Nat) : List Obligation :=
  let p := first (c.newSizes + t.depth)
  let q := c.back i p
  let lane := (c.origin i).lane.at p
  match (t.stmt.at p).agree (((c.old old i).stmt.at q).widen c.widened lane) with
  | none => plain (told i "another computation or batch layout in new statement") false
  | some same => [⟨c.newSizes + t.depth, c.given :: t.conds.map (·.at p),
      [⟨told i "the old instance and lane of new statement", [],
        all (.le (.const 0) lane ::
          .le (.add lane (.const 1)) (c.laneCount.at p) ::
          (c.old old i).conds.map (·.at q) ++ same)⟩]⟩]

def stillRuns (old new : List Site) (k : Nat) : Obligation :=
  let s := old.getD k default
  let p := first (c.newSizes + 1 + s.depth)
  let pOld := c.oldAtImage p
  let bVar : Ix := .var c.newSizes
  ⟨c.newSizes + 1 + s.depth,
    c.given :: .le (.const 0) bVar :: .le (.add bVar (.const 1)) (c.laneCount.at p) ::
      s.conds.map (·.at pOld),
    [⟨told k "every batched instance runs of old statement", [],
      any <| (c.images.getD k []).map fun x =>
        let t := new.getD x.site default
        let q : Place := fun m => bif Nat.blt m c.newSizes then .var m
          else (x.loops.getD (m - c.newSizes) (.const 0)).at p
        if x.site < new.length ∧ (c.origin x.site).site = k ∧ x.loops.length = t.depth ∧
            (c.origin x.site).loops.length = s.depth then
          all (x.when.at p ::
            .eq ((c.origin x.site).lane.at q) bVar ::
            t.conds.map (·.at q) ++
            equal ((c.origin x.site).loops.map (·.at q)) (vars (c.newSizes + 1) s.depth))
        else .no⟩]⟩

def runsOnce (new : List Site) (i j : Nat) : List Obligation :=
  if (c.origin i).site = (c.origin j).site then
    let s := new.getD i default
    let t := new.getD j default
    let p := first (c.newSizes + s.depth)
    let q := second c.newSizes s.depth
    [⟨c.newSizes + s.depth + t.depth,
      c.given :: s.conds.map (·.at p) ++ t.conds.map (·.at q),
      [⟨told j (told i "one batched instance runs twice, in new statements"),
        .eq ((c.origin i).lane.at p) ((c.origin j).lane.at q) ::
          equal ((c.origin i).loops.map (·.at p)) ((c.origin j).loops.map (·.at q)),
        if i = j then all (equal (vars c.newSizes s.depth) (vars (c.newSizes + s.depth) t.depth))
        else .no⟩]⟩]
  else []

def inOrder (old new : List Site) (i j : Nat) : Obligation :=
  let s := new.getD i default
  let t := new.getD j default
  let p := first (c.newSizes + s.depth)
  let q := second c.newSizes s.depth
  let bi := c.back i p
  let bj := c.back j q
  let oldI := c.old old i
  let oldJ := c.old old j
  let earlier := cases (oldI.time.map (·.at bi)) (oldJ.time.map (·.at bj))
  let now := s.time.map (·.at p)
  let after := t.time.map (·.at q)
  let sameLane := Cond.eq ((c.origin i).lane.at p) ((c.origin j).lane.at q)
  ⟨c.newSizes + s.depth + t.depth, c.given :: s.conds.map (·.at p) ++ t.conds.map (·.at q),
    (oldI.stmt.conflicts oldJ.stmt).flatMap fun (a, b) => earlier.map fun was =>
      ⟨told j (told i s!"the in-lane order at {a.array} of new statements"),
        sameLane :: equal (a.index.map (·.at bi)) (b.index.map (·.at bj)) ++ was,
        kept (c.levels i j a.array) 0 now after⟩⟩

def obligations (source target : Code) : List Obligation :=
  let old := source.sites c.oldSizes
  let new := target.sites c.newSizes
  let each := List.range new.length
  c.shapes source target old new ++
  each.flatMap (fun i => c.comesFrom old (new.getD i default) i) ++
  (List.range old.length).map (c.stillRuns old new) ++
  each.flatMap (fun j => (List.range (j + 1)).flatMap fun i => c.runsOnce new i j) ++
  each.flatMap (fun i => each.map fun j => c.inOrder old new i j)

/-! ## Soundness -/

section
variable {c} {source target : Code} {e : Env}

def oldEnv (c : BatchCert) (e : Env) : Env := c.oldSizeExprs.map (·.eval e)

def loops (c : BatchCert) (i : Nat) (f : Env) : Env := (c.origin i).loops.map (·.eval f)

private theorem back_gives {i : Nat} {p : Place} {e l f : Env}
    (h : p.Gives (e ++ l) f)
    (hpf : ∀ k < c.newSizes, (p k).eval (e ++ l) = e.getD k 0)
    (hscoped : c.oldSizeExprs.all (·.scoped c.newSizes) = true) :
    (c.back i p).Gives (e ++ l) (c.oldEnv e ++ c.loops i f) := by
  intro k
  have hlen : (c.oldEnv e).length = c.oldSizes := by simp [oldEnv, oldSizes]
  by_cases hk : k < c.oldSizes
  · rw [back, below hk]
    have hk' : k < c.oldSizeExprs.length := hk
    have hsc : (c.oldSizeExprs[k]).scoped c.newSizes = true :=
      (List.all_eq_true.mp hscoped) _ (List.getElem_mem hk')
    have hev : ∀ (x : Ix), x.scoped c.newSizes = true → (x.at p).eval (e ++ l) = x.eval e := by
      intro x hx
      induction x with
      | var m =>
        simp only [Ix.scoped, decide_eq_true_eq] at hx
        simp [Ix.at, Ix.eval, hpf m hx]
      | const _ => rfl
      | add _ _ iha ihb | min _ _ iha ihb | max _ _ iha ihb =>
        simp only [Ix.scoped, Bool.and_eq_true] at hx
        simp [Ix.at, Ix.eval, iha hx.1, ihb hx.2]
      | mul _ _ ih | div _ _ ih | mod _ _ ih =>
        simp [Ix.at, Ix.eval, ih hx]
    simp only [List.getD_eq_getElem?_getD]
    rw [List.getElem?_eq_getElem hk', List.getElem?_append_left (hlen ▸ hk)]
    simp only [Option.getD_some, oldEnv, List.getElem?_map, List.getElem?_eq_getElem hk',
      Option.map_some]
    exact hev _ hsc
  · rw [back, beyond hk]
    have hge : (c.oldEnv e).length ≤ k := hlen ▸ Nat.le_of_not_lt hk
    simp only [Ix.eval_at h, List.getD_eq_getElem?_getD, List.getElem?_append_right hge,
      hlen, loops, List.getElem?_map]
    cases (c.origin i).loops[k - c.oldSizes]? <;> rfl

private theorem oldAtImage_gives {e : Env} {b : Int} {v : Env}
    (he : e.length = c.newSizes)
    (hscoped : c.oldSizeExprs.all (·.scoped c.newSizes) = true) :
    (c.oldAtImage (first (c.newSizes + 1 + v.length))).Gives
      (e ++ b :: v) (c.oldEnv e ++ v) := by
  intro k
  have hlen : (c.oldEnv e).length = c.oldSizes := by simp [oldEnv, oldSizes]
  have hp : (first (c.newSizes + 1 + v.length)).Gives (e ++ b :: v) (e ++ b :: v) := by
    have := first_gives (e := e ++ b :: v) (v := []) (n := c.newSizes + 1 + v.length)
      (by simp [he]; omega)
    simpa using this
  by_cases hk : k < c.oldSizes
  · rw [oldAtImage, below hk]
    have hk' : k < c.oldSizeExprs.length := hk
    have hsc : (c.oldSizeExprs[k]).scoped c.newSizes = true :=
      (List.all_eq_true.mp hscoped) _ (List.getElem_mem hk')
    simp only [List.getD_eq_getElem?_getD]
    rw [List.getElem?_eq_getElem hk', List.getElem?_append_left (hlen ▸ hk)]
    simp only [Option.getD_some, oldEnv, List.getElem?_map, List.getElem?_eq_getElem hk',
      Option.map_some]
    rw [Ix.eval_at hp, Ix.eval_scoped (he ▸ hsc)]
  · rw [oldAtImage, beyond hk]
    have hge : (c.oldEnv e).length ≤ k := hlen ▸ Nat.le_of_not_lt hk
    have h1 : (first (c.newSizes + 1 + v.length) (c.newSizes + 1 + (k - c.oldSizes))).eval
        (e ++ b :: v) = (e ++ b :: v).getD (c.newSizes + 1 + (k - c.oldSizes)) 0 := hp _
    rw [h1]
    simp only [List.getD_eq_getElem?_getD, List.getElem?_append_right hge, hlen]
    have hge2 : e.length ≤ c.newSizes + 1 + (k - c.oldSizes) := by omega
    rw [List.getElem?_append_right hge2, he]
    have hsub : c.newSizes + 1 + (k - c.oldSizes) - c.newSizes = (k - c.oldSizes) + 1 := by omega
    rw [hsub]
    rfl

private theorem precedes_asymm {α : Type} {l : List α} {x y : α}
    (hnd : l.Nodup) (h1 : List.Sublist [x, y] l) (h2 : List.Sublist [y, x] l) : False := by
  have hxy : x ≠ y := by
    have := h1.nodup hnd
    simp at this
    exact this
  obtain ⟨s, t, rfl⟩ := List.append_of_mem (h1.subset List.mem_cons_self)
  have hxnot : x ∉ s ++ t := by
    have := (List.perm_middle (a := x) (l₁ := s) (l₂ := t)).nodup_iff.mp hnd
    exact (List.nodup_cons.mp this).1
  have hy_in_t : y ∈ t := by
    obtain ⟨a, b, hab, ha, hb⟩ := List.sublist_append_iff.mp h1
    cases a with
    | cons a as =>
      have : a = x := by simp at hab; exact hab.1.symm
      exact absurd (List.mem_append_left t (this ▸ ha.subset List.mem_cons_self)) hxnot
    | nil =>
      simp only [List.nil_append] at hab
      have hxb : [x, y].Sublist (x :: t) := hab ▸ hb
      have hyx : y ∈ x :: t := hxb.subset (List.mem_cons_of_mem _ List.mem_cons_self)
      exact (List.mem_cons.mp hyx).resolve_left hxy.symm
  have hy_in_s : y ∈ s := by
    obtain ⟨a, b, hab, ha, hb⟩ := List.sublist_append_iff.mp h2
    cases b with
    | nil =>
      simp only [List.append_nil] at hab
      exact absurd
        (List.mem_append_left t ((hab ▸ ha).subset (List.mem_cons_of_mem _ List.mem_cons_self)))
        hxnot
    | cons b bs =>
      cases a with
      | nil =>
        simp only [List.nil_append] at hab
        have hyx : [y, x].Sublist ([x] ++ t) := hab ▸ hb
        obtain ⟨c, d, hcd, hc, hd⟩ := List.sublist_append_iff.mp hyx
        cases c with
        | nil =>
          simp only [List.nil_append] at hcd
          exact absurd
            (List.mem_append_right s
              ((hcd ▸ hd).subset (List.mem_cons_of_mem _ List.mem_cons_self)))
            hxnot
        | cons c cs =>
          have hcy : c = y := by simp at hcd; exact hcd.1.symm
          have hcx : c = x := List.mem_singleton.mp (hc.subset List.mem_cons_self)
          exact (hxy (hcx.symm.trans hcy)).elim
      | cons a as =>
        have : a = y := by simp at hab; exact hab.1.symm
        exact this ▸ ha.subset List.mem_cons_self
  have hdup : [y, y].Sublist (s ++ x :: t) :=
    (List.singleton_sublist.mpr hy_in_s).append ((List.singleton_sublist.mpr hy_in_t).cons x)
  have := hdup.nodup hnd
  simp at this

theorem same_memory (h : ∀ o ∈ c.obligations source target, o.Holds)
    (he : e.length = c.newSizes) (hg : c.given.eval e = true)
    {V : Type} (I : Interp V)
    {l : List (Time × Event)} (runs : Linearisation target e l) (m : Mem V) :
    (∀ b : Int, 0 ≤ b → b < c.laneCount.eval e →
      Mem.slice c.widened b (runAll I l m) =
        source.exec I (c.oldEnv e) (Mem.slice c.widened b m)) ∧
    (∀ cell : Cell,
      (c.widened.lookup cell.array = none ∨
        ∃ trailing lane, c.widened.lookup cell.array = some trailing ∧
          (if trailing then cell.index.getLast? else cell.index.head?) = some lane ∧
          (lane < 0 ∨ c.laneCount.eval e ≤ lane)) →
      runAll I l m cell = m cell) := by
  simp only [obligations, shapes, List.mem_append, or_imp, forall_and] at h
  obtain ⟨⟨⟨⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩, h7⟩, h8⟩ := h
  have around := plain_holds h1
  simp only [Bool.and_eq_true] at around
  obtain ⟨⟨⟨⟨hs_sc, ht_sc⟩, hg_sc⟩, hB_sc⟩, hsz_sc⟩ := around
  have nodup := of_decide_eq_true (plain_holds h2)
  have he_old : (c.oldEnv e).length = c.oldSizes := by simp [oldEnv, oldSizes]
  have hg'' : ∀ w, c.given.Holds (e ++ w) := fun w => by
    rw [Cond.holds_iff, Cond.eval_scoped (by rw [he]; exact hg_sc)]; exact hg
  have hB_eval : ∀ w, c.laneCount.eval (e ++ w) = c.laneCount.eval e := fun w =>
    Ix.eval_scoped (by rw [he]; exact hB_sc)
  generalize hS : source.sites c.oldSizes = S at *
  generalize hT : target.sites c.newSizes = T at *
  have memS : ∀ {p}, p ∈ source.trace (c.oldEnv e) ↔ _ := fun {p} =>
    Code.mem_trace (code := source) (e := c.oldEnv e) (p := p) (by rw [he_old]; exact hs_sc)
  have memT : ∀ {p}, p ∈ target.trace e ↔ _ := fun {p} =>
    Code.mem_trace (code := target) (e := e) (p := p) (by rw [he]; exact ht_sc)
  rw [he_old, hS] at memS
  rw [he, hT] at memT
  have getS : ∀ s ∈ S, ∃ k < S.length, S.getD k default = s := fun s hs => by
    obtain ⟨k, hk, rfl⟩ := List.mem_iff_getElem.mp hs; exact ⟨k, hk, by simp [hk]⟩
  have getT : ∀ t ∈ T, ∃ k < T.length, T.getD k default = t := fun t ht => by
    obtain ⟨k, hk, rfl⟩ := List.mem_iff_getElem.mp ht; exact ⟨k, hk, by simp [hk]⟩
  have inS : ∀ k < S.length, S.getD k default ∈ S := fun k hk => by simp [hk]
  have inT : ∀ k < T.length, T.getD k default ∈ T := fun k hk => by simp [hk]
  have points : ∀ k < S.length,
      (S.getD k default).stmt.point = vars c.oldSizes (S.getD k default).depth := fun k hk =>
    of_decide_eq_true (plain_holds fun o ho =>
      h3 o (List.mem_flatMap.mpr ⟨k, List.mem_range.mpr hk, List.mem_append_left _ ho⟩))
  have writtenW : ∀ k < S.length,
      (c.widened.lookup (S.getD k default).stmt.write.array).isSome = true := fun k hk =>
    plain_holds fun o ho =>
      h3 o (List.mem_flatMap.mpr ⟨k, List.mem_range.mpr hk, List.mem_append_right _ ho⟩)
  have origins : ∀ i < T.length, (c.origin i).site < S.length ∧
      (c.origin i).loops.length = (c.old S i).depth := fun i hi =>
    of_decide_eq_true (plain_holds fun o ho =>
      h4 o (List.mem_flatMap.mpr ⟨i, List.mem_range.mpr hi, ho⟩))
  have one : ∀ k < S.length, ∀ k' < S.length, ∀ v v' : Env,
      v.length = (S.getD k default).depth → v'.length = (S.getD k' default).depth →
      (S.getD k default).stmt.event (c.oldEnv e ++ v) =
        (S.getD k' default).stmt.event (c.oldEnv e ++ v') →
      k = k' ∧ v = v' := by
    intro k hk k' hk' v v' hv hv' heq
    simp only [Stmt.event, Event.mk.injEq] at heq
    have hkk : k = k' := by
      have differ := List.pairwise_iff_getElem.mp nodup
      have hl := heq.1
      simp only [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem, hk, hk',
        Option.getD_some] at hl
      rcases Nat.lt_trichotomy k k' with hlt | rfl | hlt
      · have := differ k k' (by simpa using hk) (by simpa using hk') hlt
        simp only [List.getElem_map] at this
        exact (this hl).elim
      · rfl
      · have := differ k' k (by simpa using hk') (by simpa using hk) hlt
        simp only [List.getElem_map] at this
        exact (this hl.symm).elim
    subst hkk
    have h2' := heq.2.1
    rw [points k hk] at h2'
    have a := vars_eval (c.oldEnv e) v []
    have b := vars_eval (c.oldEnv e) v' []
    simp only [List.append_nil, he_old, hv, hv'] at a b
    exact ⟨rfl, a.symm.trans (h2'.trans b)⟩
  -- Every target instance is a widened source instance in a valid lane.
  have down : ∀ i < T.length, ∀ w : Env, w.length = (T.getD i default).depth →
      (∀ x ∈ (T.getD i default).conds, x.eval (e ++ w) = true) →
      let b := (c.origin i).lane.eval (e ++ w)
      0 ≤ b ∧ b < c.laneCount.eval e ∧
      (c.loops i (e ++ w)).length = (c.old S i).depth ∧
      (∀ x ∈ (c.old S i).conds, x.eval (c.oldEnv e ++ c.loops i (e ++ w)) = true) ∧
      (T.getD i default).stmt.event (e ++ w) =
        widenEvent c.widened b
          ((c.old S i).stmt.event (c.oldEnv e ++ c.loops i (e ++ w))) := by
    intro i hi w hw hc
    have hp : (first (c.newSizes + (T.getD i default).depth)).Gives (e ++ w) (e ++ w) := by
      simpa using first_gives (e := e ++ w) (v := []) (by simp [he, hw])
    have hpf : ∀ k < c.newSizes,
        (first (c.newSizes + (T.getD i default).depth) k).eval (e ++ w) = e.getD k 0 := by
      intro k hk
      rw [hp k, List.getD_eq_getElem?_getD, List.getD_eq_getElem?_getD,
        List.getElem?_append_left (he ▸ hk)]
    have hq := back_gives (i := i) hp hpf hsz_sc
    have h := fun o ho => h5 o (List.mem_flatMap.mpr ⟨i, List.mem_range.mpr hi, ho⟩)
    simp only [comesFrom] at h
    split at h
    · exact absurd (plain_holds h) (by simp)
    · rename_i same hs
      have := h _ List.mem_cons_self (e ++ w) (by simp [he, hw]) (by
        simp only [List.mem_cons, forall_eq_or_imp]
        exact ⟨hg'' _, (Certificate.conds_at hp).mpr hc⟩) _ List.mem_cons_self (by simp)
      simp only [all_holds, List.mem_cons, List.mem_append, or_imp, forall_and, forall_eq] at this
      obtain ⟨⟨hlo, hhi, hconds⟩, hsame⟩ := this
      simp only [Cond.Holds, Ix.eval, Ix.eval_at hp, hB_eval] at hlo hhi
      refine ⟨hlo, by omega, by simp [loops, (origins i hi).2], (Certificate.conds_at hq).mp hconds, ?_⟩
      have hev := Stmt.agree_event hs hsame
      rw [Stmt.event_at hp, Stmt.event_widen, Stmt.event_at hq, Ix.eval_at hp] at hev
      exact hev
  -- Every (lane, old instance) runs in target.
  have up : ∀ k < S.length, ∀ b : Int, 0 ≤ b → b < c.laneCount.eval e →
      ∀ v : Env, v.length = (S.getD k default).depth →
      (∀ x ∈ (S.getD k default).conds, x.eval (c.oldEnv e ++ v) = true) →
      ∃ i < T.length, ∃ w : Env, w.length = (T.getD i default).depth ∧
        (∀ x ∈ (T.getD i default).conds, x.eval (e ++ w) = true) ∧
        (c.origin i).site = k ∧ (c.origin i).lane.eval (e ++ w) = b ∧
        c.loops i (e ++ w) = v := by
    intro k hk b hb0 hbB v hv hc
    have hp : (first (c.newSizes + 1 + (S.getD k default).depth)).Gives (e ++ b :: v) (e ++ b :: v) := by
      have := first_gives (e := e ++ b :: v) (v := [])
        (n := c.newSizes + 1 + (S.getD k default).depth) (by simp [he, hv]; omega)
      simpa using this
    have hpOld := oldAtImage_gives (b := b) (v := v) he hsz_sc
    have hvarB : (Ix.var c.newSizes).eval (e ++ b :: v) = b := by
      simp [Ix.eval, List.getD_eq_getElem?_getD, he]
    have := h6 _ (List.mem_map.mpr ⟨k, List.mem_range.mpr hk, rfl⟩) (e ++ b :: v)
      (by simp [stillRuns, he, hv]; omega) (by
        simp only [stillRuns, List.mem_cons, forall_eq_or_imp]
        refine ⟨hg'' _, ?_, ?_, ?_⟩
        · change (Ix.const 0).eval (e ++ b :: v) ≤ (Ix.var c.newSizes).eval (e ++ b :: v)
          rw [hvarB]; exact hb0
        · change (Ix.var c.newSizes).eval (e ++ b :: v) + 1 ≤ (c.laneCount.at _).eval (e ++ b :: v)
          rw [hvarB, Ix.eval_at hp, hB_eval]; omega
        · rw [hv] at hpOld
          exact (Certificate.conds_at hpOld).mpr hc)
      _ List.mem_cons_self (by simp)
    simp only [any_holds, List.mem_map] at this
    obtain ⟨_, ⟨x, _, rfl⟩, h⟩ := this
    split at h
    · rename_i hx
      obtain ⟨hx1, hx2, hx3, hx4⟩ := hx
      simp only [all_holds, List.mem_cons, List.mem_append, or_imp, forall_and,
        forall_eq] at h
      have hq := Certificate.mapped_gives (ls := x.loops) he hp
      obtain ⟨⟨_, hlane, hcondsT⟩, heqL⟩ := h
      refine ⟨x.site, hx1, x.loops.map (·.eval (e ++ b :: v)), by simpa using hx3,
        (Certificate.conds_at hq).mp hcondsT, hx2, ?_, ?_⟩
      · simp only [Cond.Holds, Ix.eval_at hq, hvarB] at hlane
        exact hlane
      · have h3 := (equal_holds (by simp [vars, hx4])).mp heqL
        have h4 := vars_eval (e ++ [b]) v []
        simp only [List.length_append, List.length_cons, List.length_nil, List.append_assoc,
          List.cons_append, List.nil_append, List.append_nil, he, hv] at h4
        rw [Certificate.at_eval hq, h4] at h3
        exact h3
    · exact (Cond.not_no h).elim
  -- And each (lane, old instance) runs at most once.
  have once : ∀ i j, i ≤ j → j < T.length → ∀ w w' : Env,
      w.length = (T.getD i default).depth → w'.length = (T.getD j default).depth →
      (∀ x ∈ (T.getD i default).conds, x.eval (e ++ w) = true) →
      (∀ x ∈ (T.getD j default).conds, x.eval (e ++ w') = true) →
      (c.origin i).site = (c.origin j).site →
      (c.origin i).lane.eval (e ++ w) = (c.origin j).lane.eval (e ++ w') →
      c.loops i (e ++ w) = c.loops j (e ++ w') → i = j ∧ w = w' := by
    intro i j hij hj w w' hw hw' hc hc' hs hlane hl
    have hp : (first (c.newSizes + (T.getD i default).depth)).Gives (e ++ (w ++ w')) (e ++ w) := by
      simpa using first_gives (e := e ++ w) (v := w') (by simp [he, hw])
    have hq := second_gives (w := w') he hw
    have h := fun o ho => h7 o (List.mem_flatMap.mpr ⟨j, List.mem_range.mpr hj,
      List.mem_flatMap.mpr ⟨i, List.mem_range.mpr (Nat.lt_succ_of_le hij), ho⟩⟩)
    simp only [runsOnce, hs, ite_true] at h
    have olds : (c.origin i).loops.length = (c.origin j).loops.length := by
      rw [(origins i (Nat.lt_of_le_of_lt hij hj)).2, (origins j hj).2, old, old, hs]
    have := h _ List.mem_cons_self (e ++ (w ++ w')) (by simp [he, hw, hw', Nat.add_assoc]) (by
      simp only [List.mem_cons, List.mem_append, or_imp, forall_and, forall_eq]
      exact ⟨⟨hg'' _, (Certificate.conds_at hp).mpr hc⟩, (Certificate.conds_at hq).mpr hc'⟩) _ List.mem_cons_self (by
      simp only [List.mem_cons, forall_eq_or_imp]
      refine ⟨?_, ?_⟩
      · simp only [Cond.Holds, Ix.eval_at hp, Ix.eval_at hq]; exact hlane
      · rw [equal_holds (by simpa using olds), Certificate.at_eval hp, Certificate.at_eval hq]; exact hl)
    split at this
    · rename_i hij'
      subst hij'
      rw [all_holds, equal_holds (by simp [vars])] at this
      have a := vars_eval e w w'
      have b := vars_eval (e ++ w) w' []
      simp only [List.length_append, List.append_nil, List.append_assoc, he, hw, hw'] at a b
      exact ⟨rfl, a.symm.trans (this.trans b)⟩
    · exact (Cond.not_no this).elim
  have nodupS : ((source.trace (c.oldEnv e)).map (·.2)).Nodup := by
    refine Code.trace_nodup ?_
    rintro _ hp _ hq hlt heq
    obtain ⟨s, hs, v, hv, _, rfl⟩ := memS.mp hp
    obtain ⟨t, ht, w, hw, _, rfl⟩ := memS.mp hq
    obtain ⟨k, hk, rfl⟩ := getS s hs
    obtain ⟨k', hk', rfl⟩ := getS t ht
    obtain ⟨rfl, rfl⟩ := one k hk k' hk' v w hv hw heq
    exact earlier_asymm hlt hlt
  have nodupT : ((target.trace e).map (·.2)).Nodup := by
    refine Code.trace_nodup ?_
    rintro _ hp _ hq hlt heq
    obtain ⟨s, hs, v, hv, hc, rfl⟩ := memT.mp hp
    obtain ⟨t, ht, w, hw, hd, rfl⟩ := memT.mp hq
    obtain ⟨i, hi, rfl⟩ := getT s hs
    obtain ⟨j, hj, rfl⟩ := getT t ht
    obtain ⟨_, _, a1, _, a3⟩ := down i hi v hv hc
    obtain ⟨_, _, b1, _, b3⟩ := down j hj w hw hd
    obtain ⟨hlane, hev⟩ := widenEvent_inj (a3.symm.trans (heq.trans b3))
    obtain ⟨hk, hl⟩ := one _ (origins i hi).1 _ (origins j hj).1 _ _ a1 b1 hev
    have : i = j ∧ v = w := by
      rcases Nat.le_total i j with hij | hij
      · exact once i j hij hj v w hv hw hc hd hk hlane hl
      · have := once j i hij hi w v hw hv hd hc hk.symm hlane.symm hl.symm
        exact ⟨this.1.symm, this.2.symm⟩
    obtain ⟨rfl, rfl⟩ := this
    exact earlier_asymm hlt hlt
  have hdecExists : ∀ x ∈ (target.trace e).map (·.2),
      ∃ b : Int, ∃ y ∈ (source.trace (c.oldEnv e)).map (·.2),
        x = widenEvent c.widened b y ∧
        (c.widened.lookup y.write.array).isSome = true ∧ 0 ≤ b ∧ b < c.laneCount.eval e := by
    intro x hx
    obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hx
    obtain ⟨t, ht, w, hw, hd, rfl⟩ := memT.mp hp
    obtain ⟨i, hi, rfl⟩ := getT t ht
    obtain ⟨hb0, hbB, hlen, hconds, hev⟩ := down i hi w hw hd
    refine ⟨(c.origin i).lane.eval (e ++ w),
      (c.old S i).stmt.event (c.oldEnv e ++ c.loops i (e ++ w)),
      List.mem_map.mpr ⟨_, memS.mpr ⟨_, inS _ (origins i hi).1, _, hlen, hconds, rfl⟩, rfl⟩,
      hev, ?_, hb0, hbB⟩
    exact writtenW _ (origins i hi).1
  let decode : Event → Int × Event := fun x =>
    @dite _ (∃ bx : Int × Event, x = widenEvent c.widened bx.1 bx.2) (Classical.propDecidable _)
      (fun hx => Classical.choose hx) (fun _ => (0, x))
  have hdecode_eq : ∀ b y, decode (widenEvent c.widened b y) = (b, y) := by
    intro b y
    have hex : ∃ bx : Int × Event,
        widenEvent c.widened b y = widenEvent c.widened bx.1 bx.2 := ⟨(b, y), rfl⟩
    have hch := Classical.choose_spec hex
    have hinj := widenEvent_inj hch
    dsimp only [decode]
    split
    · exact Prod.ext hinj.1.symm hinj.2.symm
    · rename_i hneg; exact (hneg hex).elim
  have hdecL : ∀ p ∈ l, p.2 = widenEvent c.widened (decode p.2).1 (decode p.2).2 ∧
      (c.widened.lookup (decode p.2).2.write.array).isSome = true ∧
      0 ≤ (decode p.2).1 ∧ (decode p.2).1 < c.laneCount.eval e := by
    intro p hp
    have hpT : p ∈ target.trace e := runs.perm.subset hp
    obtain ⟨b, y, _, heq, hw, hb0, hbB⟩ := hdecExists p.2 (List.mem_map_of_mem hpT)
    rw [heq, hdecode_eq]
    exact ⟨rfl, hw, hb0, hbB⟩
  constructor
  · -- Per-lane equivalence
    intro b hb0 hbB
    rw [slice_runAll_filter I c.widened b l decode
      (fun p hp => ⟨(hdecL p hp).1, (hdecL p hp).2.1⟩) m]
    rw [Code.exec_eq, runAll_eq]
    let laneList := (l.filter fun p => decide ((decode p.2).1 = b)).map fun p => (decode p.2).2
    have hnodupL : (l.map (·.2)).Nodup := (runs.perm.map (·.2)).nodup_iff.mpr nodupT
    have hnodupLane : laneList.Nodup := by
      have hsub : (l.filter fun p => decide ((decode p.2).1 = b)).Sublist l := List.filter_sublist
      have hnd1 : ((l.filter fun p => decide ((decode p.2).1 = b)).map (·.2)).Nodup :=
        hnodupL.sublist (hsub.map (·.2))
      have hinj : ∀ p ∈ l.filter (fun p => decide ((decode p.2).1 = b)),
          ∀ q ∈ l.filter (fun p => decide ((decode p.2).1 = b)),
          (decode p.2).2 = (decode q.2).2 → p.2 = q.2 := by
        intro p hp q hq heq
        have hp' := List.mem_filter.mp hp
        have hq' := List.mem_filter.mp hq
        have hb1 : (decode p.2).1 = b := of_decide_eq_true hp'.2
        have hb2 : (decode q.2).1 = b := of_decide_eq_true hq'.2
        calc p.2 = widenEvent c.widened (decode p.2).1 (decode p.2).2 := (hdecL p hp'.1).1
          _ = widenEvent c.widened b (decode q.2).2 := by rw [hb1, heq]
          _ = widenEvent c.widened (decode q.2).1 (decode q.2).2 := by rw [hb2]
          _ = q.2 := (hdecL q hq'.1).1.symm
      clear hsub hnodupL
      change ((l.filter fun p => decide ((decode p.2).1 = b)).map fun p => (decode p.2).2).Nodup
      generalize l.filter (fun p => decide ((decode p.2).1 = b)) = fl at hnd1 hinj ⊢
      induction fl with
      | nil => exact List.nodup_nil
      | cons a rest ihr =>
        simp only [List.map_cons, List.nodup_cons] at hnd1 ⊢
        refine ⟨?_, ihr hnd1.2 (fun p hp q hq => hinj p (List.mem_cons_of_mem _ hp)
          q (List.mem_cons_of_mem _ hq))⟩
        intro hmem
        obtain ⟨q, hq, heq⟩ := List.mem_map.mp hmem
        have := hinj a List.mem_cons_self q (List.mem_cons_of_mem _ hq) heq.symm
        exact hnd1.1 (List.mem_map.mpr ⟨q, hq, this.symm⟩)
    have hsame : ∀ y, y ∈ (source.trace (c.oldEnv e)).map (·.2) ↔ y ∈ laneList := by
      intro y
      constructor
      · intro hy
        obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hy
        obtain ⟨s, hs, v, hv, hcond, rfl⟩ := memS.mp hp
        obtain ⟨k, hk, rfl⟩ := getS s hs
        obtain ⟨i, hi, w, hw, hcondT, hsite, hlane, hloops⟩ := up k hk b hb0 hbB v hv hcond
        have hpT : (T.getD i default).run (e ++ w) ∈ target.trace e :=
          memT.mpr ⟨_, inT i hi, w, hw, hcondT, rfl⟩
        have hpL : (T.getD i default).run (e ++ w) ∈ l := runs.perm.symm.subset hpT
        have hev := (down i hi w hw hcondT).2.2.2.2
        simp only [old, hsite, hloops, hlane] at hev
        refine List.mem_map.mpr ⟨(T.getD i default).run (e ++ w),
          List.mem_filter.mpr ⟨hpL, ?_⟩, ?_⟩
        · simp only [Site.run, hev, hdecode_eq, decide_true]
        · simp only [Site.run, hev, hdecode_eq]
      · intro hy
        obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hy
        have hp' := List.mem_filter.mp hp
        have hpT : p ∈ target.trace e := runs.perm.subset hp'.1
        obtain ⟨b', y', hy', heq, _, _, _⟩ := hdecExists p.2 (List.mem_map_of_mem hpT)
        show (decode p.2).2 ∈ (source.trace (c.oldEnv e)).map (·.2)
        rw [heq, hdecode_eq]
        exact hy'
    have hperm : ((source.trace (c.oldEnv e)).map (·.2)).Perm laneList :=
      perm_of_nodup nodupS hnodupLane hsame
    refine (Loopty.same_memory I ((source.trace (c.oldEnv e)).map (·.2)) laneList
      (Mem.slice c.widened b m) nodupS hperm ?_).symm
    intro x y hprec hconf
    obtain ⟨p, hp, q, hq, rfl, rfl, hlt⟩ :
        ∃ p ∈ source.trace (c.oldEnv e), ∃ q ∈ source.trace (c.oldEnv e),
          p.2 = x ∧ q.2 = y ∧ earlier p.1 q.1 = true := by
      have hxM : x ∈ (source.trace (c.oldEnv e)).map (·.2) :=
        hprec.subset List.mem_cons_self
      have hyM : y ∈ (source.trace (c.oldEnv e)).map (·.2) :=
        hprec.subset (List.mem_cons_of_mem _ List.mem_cons_self)
      obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hxM
      obtain ⟨q, hq, rfl⟩ := List.mem_map.mp hyM
      have hne : p.2 ≠ q.2 := fun heq => by
        have h2 := nodupS.sublist hprec
        simp [heq] at h2
      have hpq : p ≠ q := fun h => hne (congrArg Prod.snd h)
      rcases precedes_or hp hq hpq with hsub | hsub
      · have hpw := (source.trace_earlier (c.oldEnv e)).sublist hsub
        simp only [List.pairwise_cons, List.mem_singleton, forall_eq] at hpw
        exact ⟨p, hp, q, hq, rfl, rfl, hpw.1⟩
      · exfalso
        exact precedes_asymm nodupS hprec (hsub.map Prod.snd)
    have hpL_mem : p.2 ∈ laneList := (hsame p.2).mp (List.mem_map_of_mem hp)
    have hqL_mem : q.2 ∈ laneList := (hsame q.2).mp (List.mem_map_of_mem hq)
    obtain ⟨p', hp', ep'⟩ := List.mem_map.mp hpL_mem
    obtain ⟨q', hq', eq'⟩ := List.mem_map.mp hqL_mem
    have hp'F := List.mem_filter.mp hp'
    have hq'F := List.mem_filter.mp hq'
    have hp'T : p' ∈ target.trace e := runs.perm.subset hp'F.1
    have hq'T : q' ∈ target.trace e := runs.perm.subset hq'F.1
    have hpb : (decode p'.2).1 = b := of_decide_eq_true hp'F.2
    have hqb : (decode q'.2).1 = b := of_decide_eq_true hq'F.2
    have hp'eq : p'.2 = widenEvent c.widened b p.2 := by
      have := (hdecL p' hp'F.1).1; rw [hpb, ep'] at this; exact this
    have hq'eq : q'.2 = widenEvent c.widened b q.2 := by
      have := (hdecL q' hq'F.1).1; rw [hqb, eq'] at this; exact this
    have hbef : before p'.1 q'.1 = true := by
      obtain ⟨s, hs, v, hv, _, rfl⟩ := memS.mp hp
      obtain ⟨t, ht, v', hv', _, rfl⟩ := memS.mp hq
      obtain ⟨k, hk, rfl⟩ := getS s hs
      obtain ⟨k', hk', rfl⟩ := getS t ht
      obtain ⟨s', hs', w, hw, hd, rfl⟩ := memT.mp hp'T
      obtain ⟨t', ht', w', hw', hd', rfl⟩ := memT.mp hq'T
      obtain ⟨i, hi, rfl⟩ := getT s' hs'
      obtain ⟨j, hj, rfl⟩ := getT t' ht'
      obtain ⟨_, _, a1, _, a3⟩ := down i hi w hw hd
      obtain ⟨_, _, b1, _, b3⟩ := down j hj w' hw' hd'
      obtain ⟨hl1, he1⟩ := widenEvent_inj (a3.symm.trans hp'eq)
      obtain ⟨hl2, he2⟩ := widenEvent_inj (b3.symm.trans hq'eq)
      obtain ⟨rfl, rfl⟩ := one _ (origins i hi).1 _ hk _ _ a1 hv he1
      obtain ⟨rfl, rfl⟩ := one _ (origins j hj).1 _ hk' _ _ b1 hv' he2
      have hP : (first (c.newSizes + (T.getD i default).depth)).Gives (e ++ (w ++ w')) (e ++ w) := by
        simpa using first_gives (e := e ++ w) (v := w') (by simp [he, hw])
      have hQ := second_gives (w := w') he hw
      have hPf : ∀ m < c.newSizes,
          (first (c.newSizes + (T.getD i default).depth) m).eval (e ++ (w ++ w')) = e.getD m 0 := by
        intro m hm
        rw [hP m, List.getD_eq_getElem?_getD, List.getD_eq_getElem?_getD,
          List.getElem?_append_left (he ▸ hm)]
      have hQf : ∀ m < c.newSizes, (second c.newSizes (T.getD i default).depth m).eval
          (e ++ (w ++ w')) = e.getD m 0 := by
        intro m hm
        rw [hQ m, List.getD_eq_getElem?_getD, List.getD_eq_getElem?_getD,
          List.getElem?_append_left (he ▸ hm)]
      have hBI := back_gives (i := i) hP hPf hsz_sc
      have hBJ := back_gives (i := j) hQ hQf hsz_sc
      have marks : ∀ (ts : List Mark) (p : Place) (l f : Env), p.Gives l f →
          (ts.map (·.at p)).map (Mark.eval l) = ts.map (Mark.eval f) := by
        intro ts p l f h'
        simp only [List.map_map, List.map_inj_left]
        intro x _; cases x <;> simp [Mark.at, Mark.eval, Ix.eval_at h']
      have hlt' := hlt
      simp only [Site.run, Site.time_at] at hlt'
      rw [← marks _ _ _ _ hBI, ← marks _ _ _ _ hBJ] at hlt'
      obtain ⟨was, hwas, hcase⟩ := cases_holds hlt'
      obtain ⟨⟨a, b'⟩, hab, hlen, hcell⟩ := Stmt.conflicts_complete hconf
      have holds := h8 _ (List.mem_flatMap.mpr ⟨i, List.mem_range.mpr hi,
        List.mem_map.mpr ⟨j, List.mem_range.mpr hj, rfl⟩⟩)
        (e ++ (w ++ w')) (by simp [inOrder, he, hw, hw', Nat.add_assoc]) (by
          simp only [inOrder, List.mem_cons, List.mem_append, or_imp, forall_and, forall_eq]
          exact ⟨⟨hg'' _, (Certificate.conds_at hP).mpr hd⟩, (Certificate.conds_at hQ).mpr hd'⟩)
        _ (List.mem_flatMap.mpr ⟨(a, b'), hab, List.mem_map_of_mem hwas⟩) (by
          simp only [List.mem_cons, List.mem_append, or_imp, forall_and, forall_eq]
          refine ⟨⟨?_, ?_⟩, hcase⟩
          · simp only [Cond.Holds, Ix.eval_at hP, Ix.eval_at hQ]; exact hl1.trans hl2.symm
          · rw [equal_holds (by simpa using hlen), Certificate.at_eval hBI, Certificate.at_eval hBJ]
            exact hcell)
      have := kept_before holds
      rwa [marks _ _ _ _ hP, marks _ _ _ _ hQ] at this
    have hpq' : p' ≠ q' := fun h => by
      have : p'.2 = q'.2 := congrArg Prod.snd h
      rw [hp'eq, hq'eq] at this
      have hev := (widenEvent_inj this).2
      have h2 := nodupS.sublist hprec
      simp [hev] at h2
    rcases precedes_or hp' hq' hpq' with hsub | hsub
    · have hm := hsub.map (fun r : Time × Event => (decode r.2).2)
      simpa [Precedes, laneList, ep', eq'] using hm
    · have hsubL : List.Sublist [q', p'] l := hsub.trans List.filter_sublist
      have hpw := runs.order.sublist hsubL
      simp only [List.pairwise_cons, List.mem_singleton, forall_eq] at hpw
      rw [hbef] at hpw; cases hpw.1
  · exact untouched_runAll I c.widened (c.laneCount.eval e) l decode hdecL m

end

end BatchCert

end Loopty
