/-!
Memory that is used again: arenas, rings, chunks, slots of a stream, barriers.

`Steps.tla` and `plan_models.py` check these at a few sizes, on Loopty's own plans.
Here the arguments are proved for every size, on their own definitions. That a plan
fits the definitions is not proved here.

A value is the name of the write that made it. If every read finds the same name in
shared memory as in memory of its own, the two programs compute the same numbers.
-/

namespace Loopty.Storage

/-! ## Two arrays on the same bytes -/

section sharing

variable {L A V : Type} [DecidableEq L] [DecidableEq A]

/-- What a read of `l` finds after the writes `h`, newest first, when every location
    has memory of its own. -/
def apart : List (L × V) → L → Option V
  | [], _ => none
  | (l', v) :: h, l => if l' = l then some v else apart h l

/-- The same when location `l` lives at address `place l`. -/
def shared (place : L → A) : List (L × V) → A → Option V
  | [], _ => none
  | (l', v) :: h, a => if place l' = a then some v else shared place h a

/-- `l` was written, and every write after its last one satisfies `P`. -/
def Since (P : L → Prop) : List (L × V) → L → Prop
  | [], _ => False
  | (l', _) :: h, l => l' = l ∨ (P l' ∧ Since P h l)

/-- If nothing was put on the address of `l` since `l` was last written, a read of
    `l` finds what it finds when no two locations share an address. -/
theorem shared_eq_apart (place : L → A) (h : List (L × V)) (l : L)
    (kept : Since (fun l' => place l' ≠ place l) h l) :
    shared place h (place l) = apart h l := by
  induction h with
  | nil => exact kept.elim
  | cons w h ih =>
    obtain ⟨l', v⟩ := w
    by_cases same : l' = l
    · simp [shared, apart, same]
    · obtain ⟨other, older⟩ := kept.resolve_left same
      simp only [shared, apart, if_neg other, if_neg same]
      exact ih older

end sharing

/-! ## The arena of a pipeline -/

/-- What `plan_arena` says of each buffer: where it starts, its size in bytes, and the
    first and the last stage that may use it. -/
structure Arena (B : Type) where
  offset : B → Nat
  size : B → Nat
  first : B → Nat
  last : B → Nat

variable {B : Type}

/-- Stage `s` lies in the interval of buffer `b`. -/
def Arena.Holds (a : Arena B) (b : B) (s : Nat) : Prop := a.first b ≤ s ∧ s ≤ a.last b

/-- What `verify_disjoint` checks: buffers whose intervals meet share no byte. -/
def Arena.Disjoint (a : Arena B) : Prop :=
  ∀ b c, b ≠ c → a.first b ≤ a.last c → a.first c ≤ a.last b →
    a.offset b + a.size b ≤ a.offset c ∨ a.offset c + a.size c ≤ a.offset b

/-- One byte of a buffer, and the stage of the access. -/
structure Byte (B : Type) where
  buffer : B
  byte : Nat
deriving DecidableEq

def Arena.place (a : Arena B) (x : Byte B) : Nat := a.offset x.buffer + x.byte

/-- Writes with the stage each happened in, newest first, forgetting the stages. -/
def puts {V : Type} (h : List (Nat × Byte B × V)) : List (Byte B × V) := h.map (·.2)

/-- Every write since the last one to `x` happened in the interval of `x`. In a
    pipeline with loops this is what an interval has to make sure of. -/
def HeldSince {V : Type} (a : Arena B) : List (Nat × Byte B × V) → Byte B → Prop
  | [], _ => False
  | (s, y, _) :: h, x => y = x ∨ (a.Holds x.buffer s ∧ HeldSince a h x)

theorem arena_reads {V : Type} [DecidableEq B] (a : Arena B) (disjoint : a.Disjoint)
    (h : List (Nat × Byte B × V)) (x : Byte B) (small : x.byte < a.size x.buffer)
    (inside : ∀ w ∈ h, a.Holds w.2.1.buffer w.1 ∧ w.2.1.byte < a.size w.2.1.buffer)
    (held : HeldSince a h x) :
    shared a.place (puts h) (a.place x) = apart (puts h) x := by
  apply shared_eq_apart
  induction h with
  | nil => exact held
  | cons w h ih =>
    obtain ⟨s, y, v⟩ := w
    by_cases same : y = x
    · exact .inl same
    · obtain ⟨holds, older⟩ := held.resolve_left same
      refine .inr ⟨?_, ih (fun w hw => inside w (by simp [hw])) older⟩
      obtain ⟨own, fits⟩ := inside (s, y, v) (by simp)
      simp only [Arena.Holds] at own holds fits
      simp only [Arena.place]
      intro clash
      by_cases buffer : y.buffer = x.buffer
      · apply same
        cases x; cases y
        simp_all
      · have := disjoint y.buffer x.buffer buffer (by omega) (by omega)
        omega

/-- A pipeline without loops runs its stages in order, and then it is enough that
    every access lies in the interval of its buffer. Here the read is in stage `r`. -/
theorem arena_reads_in_order {V : Type} [DecidableEq B] (a : Arena B)
    (disjoint : a.Disjoint) (h : List (Nat × Byte B × V)) (r : Nat) (x : Byte B)
    (small : x.byte < a.size x.buffer) (now : a.Holds x.buffer r)
    (inside : ∀ w ∈ h, a.Holds w.2.1.buffer w.1 ∧ w.2.1.byte < a.size w.2.1.buffer)
    (order : h.Pairwise fun new old => old.1 ≤ new.1) (before : ∀ w ∈ h, w.1 ≤ r)
    (written : ∃ w ∈ h, w.2.1 = x) :
    shared a.place (puts h) (a.place x) = apart (puts h) x := by
  refine arena_reads a disjoint h x small inside ?_
  induction h with
  | nil => simp at written
  | cons w h ih =>
    obtain ⟨s, y, v⟩ := w
    by_cases same : y = x
    · exact .inl same
    · obtain ⟨w, hw, hx⟩ := written
      have older : w ∈ h := by
        rcases List.mem_cons.1 hw with rfl | hw
        · exact absurd hx same
        · exact hw
      rw [List.pairwise_cons] at order
      refine .inr ⟨⟨?_, ?_⟩, ih (fun w hw => inside w (by simp [hw])) order.2
        (fun w hw => before w (by simp [hw])) ⟨w, older, hx⟩⟩
      · have := (inside w hw).1.1
        have := order.1 w older
        rw [hx] at *
        simp only at *
        omega
      · have := before (s, y, v) (by simp)
        have := now.2
        simp only at *
        omega

/-! ## The ring buffer -/

/-- The writes of rounds `0 .. n - 1`, newest first. Round `k` writes value `k`. -/
def rounds : Nat → List (Nat × Nat)
  | 0 => []
  | n + 1 => (n, n) :: rounds n

/-- After `n` rounds a ring of `w` slots still holds the last `w` values. So a read
    that looks back `d` rounds needs `d < w` after the round's own write, and `d ≤ w`
    before it. -/
theorem ring_reads (w n j : Nat) (written : j < n) (recent : n ≤ j + w) :
    shared (· % w) (rounds n) (j % w) = some j := by
  induction n with
  | zero => omega
  | succ n ih =>
    by_cases same : n = j
    · simp [rounds, shared, same]
    · have other : n % w ≠ j % w := by
        intro clash
        have hn := Nat.div_add_mod n w
        have hj := Nat.div_add_mod j w
        have more : j / w < n / w := by
          apply Nat.lt_of_mul_lt_mul_left (a := w)
          omega
        have := Nat.mul_le_mul_left w more
        rw [Nat.mul_succ] at this
        omega
      simp only [rounds, shared, if_neg other]
      exact ih (by omega) (by omega)

/-- One round further back, the value is gone, in every ring and at every round. -/
theorem ring_too_short (w n j : Nat) (slots : 0 < w) (old : j + w < n) :
    shared (· % w) (rounds n) (j % w) ≠ some j := by
  induction n with
  | zero => omega
  | succ n ih =>
    simp only [rounds, shared]
    split
    · simp only [ne_eq, Option.some.injEq]
      omega
    · rename_i other
      apply ih
      have : n ≠ j + w := fun same => other (by simp [same])
      omega

/-- Registers `0, 1, 2, ..` after `n` rounds: each round moves register `i` to `i + 1`
    and puts its own value in register 0. -/
def registers : Nat → Nat → Option Nat
  | 0, _ => none
  | n + 1, 0 => some n
  | n + 1, i + 1 => registers n i

/-- Register `d` holds the value from `d` rounds ago. -/
theorem registers_read (n d : Nat) (written : d ≤ n) :
    registers (n + 1) d = some (n - d) := by
  induction d generalizing n with
  | zero => rfl
  | succ d ih =>
    obtain _ | n := n
    · omega
    · rw [registers, ih n (by omega)]
      simp

/-! ## Chunks and halos -/

/-- Cell `x` belongs to chunk `c` of `size` cells of an array with `n` cells. -/
def InChunk (n size c x : Nat) : Prop := c * size ≤ x ∧ x < min n (c * size + size)

/-- Cell `y` is in what chunk `c` is given, with a halo of `left` and `right` cells. -/
def InWindow (n size left right c y : Nat) : Prop :=
  c * size - left ≤ y ∧ y < min n (c * size + size + right)

/-- Every cell is written by one chunk, and by no other. -/
theorem one_chunk (n size x : Nat) (some_size : 0 < size) (h : x < n) :
    InChunk n size (x / size) x ∧ ∀ c, InChunk n size c x → c = x / size := by
  have div := Nat.div_add_mod x size
  have rest := Nat.mod_lt x some_size
  rw [Nat.mul_comm] at div
  refine ⟨by unfold InChunk; omega, fun c hc => ?_⟩
  unfold InChunk at hc
  exact (Nat.div_eq_of_lt_le (by omega) (by rw [Nat.succ_mul]; omega)).symm

/-- A stencil that reads at most `left` cells back and `right` cells ahead finds them
    in its chunk's window. -/
theorem halo_holds (n size left right c x y : Nat) (hx : InChunk n size c x)
    (hy : y < n) (back : x ≤ y + left) (ahead : y ≤ x + right) :
    InWindow n size left right c y := by
  unfold InChunk at hx
  unfold InWindow
  omega

/-- With a smaller halo on the left, the first cell of a chunk misses its neighbour. -/
theorem halo_too_short (n size left less right c : Nat) (short : less < left)
    (room : left ≤ c * size) :
    ¬ InWindow n size less right c (c * size - left) := by
  unfold InWindow
  omega

/-! ## The slots of a stream -/

/-- Chunk `c` is copied in, computed and copied out. -/
inductive Work
  | copyIn (c : Nat)
  | compute (c : Nat)
  | copyOut (c : Nat)

/-- The waits that the streaming engine asks for, with `r` slots, and what follows
    from them. -/
inductive Before (r : Nat) : Work → Work → Prop
  | start (c) : Before r (.copyIn c) (.compute c)
  | finish (c) : Before r (.compute c) (.copyOut c)
  | reuseIn (c) : Before r (.compute c) (.copyIn (c + r))
  | reuseOut (c) : Before r (.copyOut c) (.compute (c + r))
  | trans {a b c} : Before r a b → Before r b c → Before r a c

/-- Two chunks use the same slot when they are a multiple of `r` apart. -/
theorem same_slot (r c d : Nat) (h : c < d) (slot : c % r = d % r) :
    ∃ m, d = c + (m + 1) * r := by
  have hc := Nat.div_add_mod c r
  have hd := Nat.div_add_mod d r
  have less : c / r < d / r := by
    apply Nat.lt_of_mul_lt_mul_left (a := r)
    omega
  refine ⟨d / r - c / r - 1, ?_⟩
  have : d / r = c / r + (d / r - c / r - 1 + 1) := by omega
  rw [this, Nat.mul_add, Nat.mul_comm r (_ + 1)] at hd
  omega

/-- When a later chunk uses the slot of an earlier one, the earlier one is done with
    it: its input was read before it is replaced, and its output was copied out. -/
theorem slot_is_free (r c d : Nat) (h : c < d) (slot : c % r = d % r) :
    Before r (.compute c) (.copyIn d) ∧ Before r (.copyOut c) (.compute d) := by
  obtain ⟨m, rfl⟩ := same_slot r c d h slot
  clear h slot
  induction m with
  | zero => simpa using ⟨.reuseIn (r := r) c, .reuseOut (r := r) c⟩
  | succ m ih =>
    have next : c + (m + 1 + 1) * r = c + (m + 1) * r + r := by
      rw [Nat.succ_mul (m + 1)]; omega
    rw [next]
    exact ⟨(ih.1.trans (.start _)).trans (.reuseIn _),
      (ih.2.trans (.finish _)).trans (.reuseOut _)⟩

def Work.rank : Work → Nat
  | .copyIn c => 3 * c
  | .compute c => 3 * c + 1
  | .copyOut c => 3 * c + 2

theorem Before.rank_lt {r : Nat} (slots : 0 < r) {a b : Work} (h : Before r a b) :
    a.rank < b.rank := by
  induction h with
  | trans _ _ first second => exact Nat.lt_trans first second
  | _ => simp only [Work.rank]; omega

/-- No work waits for itself, however many chunks and slots there are. -/
theorem no_cycle {r : Nat} (slots : 0 < r) (a : Work) : ¬ Before r a a :=
  fun h => Nat.lt_irrefl _ (h.rank_lt slots)

/-! ## Progress -/

/-- Steps that wait only for steps of a smaller rank never get stuck: as long as one
    is left, one of those left has everything it waits for. -/
theorem some_step_is_ready {S : Type} (rank : S → Nat) (waits : S → S → Prop)
    (smaller : ∀ a b, waits b a → rank a < rank b) (done : S → Prop) (s : S)
    (left : ¬ done s) : ∃ t, ¬ done t ∧ ∀ a, waits t a → done a := by
  generalize size : rank s = k
  induction k using Nat.strongRecOn generalizing s with
  | _ k ih =>
    by_cases ready : ∀ a, waits s a → done a
    · exact ⟨s, left, ready⟩
    · obtain ⟨a, ha⟩ := Classical.not_forall.1 ready
      obtain ⟨wait, open_⟩ := Classical.not_imp.1 ha
      exact ih (rank a) (size ▸ smaller a s wait) a open_ rfl

/-! ## Barriers -/

/-- A work group. `pos p` counts the phases that item `p` has finished. In phase
    `2 * r` it writes its slot, in phase `2 * r + 1` it reads any slot, and there is a
    barrier after every phase. The value in a slot is the round and the item. -/
structure Group where
  pos : Nat → Nat
  slot : Nat → Option (Nat × Nat)

def Group.act (g : Group) (place : Nat → Nat) (p : Nat) : Group where
  pos q := if q = p then g.pos p + 1 else g.pos q
  slot k := if g.pos p % 2 = 0 ∧ k = place p then some (g.pos p / 2, p) else g.slot k

/-- The barriers let item `p` go on when no item is in an earlier phase. -/
def Group.MayGo (g : Group) (items p : Nat) : Prop := ∀ q, q < items → g.pos p ≤ g.pos q

/-- The states that a group of `items` items can reach, in any interleaving. -/
inductive Reached (items : Nat) (place : Nat → Nat) : Group → Prop
  | start : Reached items place ⟨fun _ => 0, fun _ => none⟩
  | act {g} (p) (here : p < items) (go : g.MayGo items p) :
      Reached items place g → Reached items place (g.act place p)

/-- For every number of items and of rounds: an item that reads in round `r` finds in
    the slot of item `q` what `q` wrote in round `r`, not older and not newer. -/
theorem exchange_reads (items : Nat) (place : Nat → Nat)
    (own : ∀ p q, p < items → q < items → place p = place q → p = q)
    {g : Group} (reached : Reached items place g) (r p q : Nat)
    (hp : p < items) (hq : q < items) (go : g.MayGo items p)
    (reads : g.pos p = 2 * r + 1) : g.slot (place q) = some (r, q) := by
  have facts : (∀ p q, p < items → q < items → g.pos q ≤ g.pos p + 1) ∧
      ∀ q, q < items → 0 < g.pos q →
        g.slot (place q) = some ((g.pos q - 1) / 2, q) := by
    clear reads go
    induction reached with
    | start => simp
    | @act g a here may _ ih =>
      obtain ⟨close, holds⟩ := ih
      refine ⟨fun p q hp hq => ?_, fun q hq some_pos => ?_⟩
      · have near := close p q hp hq
        have low := may p hp
        have sameP : p = a → g.pos p = g.pos a := fun h => by rw [h]
        simp only [Group.act]
        split <;> split <;> omega
      · by_cases same : q = a
        · subst same
          by_cases writes : g.pos q % 2 = 0
          · simp [Group.act, writes]
          · have := holds q hq (by omega)
            have half : (g.pos q - 1) / 2 = g.pos q / 2 := by omega
            simp [Group.act, writes, this, half]
        · have other : place q ≠ place a := fun h => same (own q a hq here h)
          simp only [Group.act, if_neg same] at some_pos ⊢
          simp [other, holds q hq some_pos]
  have low := go q hq
  have high := facts.1 p q hp hq
  rw [facts.2 q hq (by omega)]
  have : (g.pos q - 1) / 2 = r := by omega
  rw [this]

/-- Some item can always go on. -/
theorem exchange_goes_on (items : Nat) (some_item : 0 < items) (g : Group) :
    ∃ p, p < items ∧ g.MayGo items p := by
  unfold Group.MayGo
  induction items with
  | zero => omega
  | succ items ih =>
    by_cases one : items = 0
    · exact ⟨0, by omega, fun q hq => by
        have : q = 0 := by omega
        simp [this]⟩
    · obtain ⟨p, hp, low⟩ := ih (by omega)
      by_cases newer : g.pos p ≤ g.pos items
      · refine ⟨p, by omega, fun q hq => ?_⟩
        by_cases last : q = items
        · simpa [last] using newer
        · exact low q (by omega)
      · refine ⟨items, by omega, fun q hq => ?_⟩
        by_cases last : q = items
        · simp [last]
        · have := low q (by omega)
          omega

end Loopty.Storage
