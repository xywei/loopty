# isl decides, Lean checks

Consider a loop over `0 <= i < n` that reads `x[i]` from a vector of
length `n`. Is every read in bounds? The question is about integers, and
the answer has to hold for every allowed length.

Loopty uses isl, a library for integer sets and relations, to answer
questions like this. A fact marked `decided` records the result. With
Lanky's optional Lean integration, Loopty can also turn supported facts
into theorems. Lean's `omega` tactic constructs proofs about integer
arithmetic. Lean checks the proofs. A successful check records `proved`
with `lean` as the checker. See [evidence labels](glossary.md#checks-and-proofs).

To try that path, run `pip install "lanky[lean]"` and install a Lean
toolchain as described in Lanky's README.

Loopty builds each theorem from its own description of the kernel.
The inputs include loop names, bounds, guards, recorded array indices,
the source order encoded by the `2d+1` vectors in `loopty.ir.flow`, and
the maps for each schedule step. Lean can therefore check the same
question independently of how isl computed or simplified the answer.

These are facts about one kernel or one schedule step. That a reordering leaves the
same memory is a theorem of its own, on [the Lean checker's page](lean-meaning.md).
For the full Soundness-by-Construction architecture — unified
`CheckedCallGate`, `lanky >= 0.18` absorbing-`REFUTED` proof lattice,
compiler-generated SHA-256 `LeanProofWitness` tokens, semantic MPI
`RankInvarianceObligation`, vectorized multi-D/ragged `RuntimeBoundsChecker`,
cross-stage `PrecisionBudget`, `lint_numerics` / `Schedule.check_cancellation()`,
and `loopty.testing.check_backends_agree` — see
[Soundness, precision & numerics](verification-and-numerics.md).

## What it looks like

With Lean installed, run the following command to inspect the ledger
of checks for the stencil and its schedule changes.

```console
$ loopty check --table examples/stencil_skew.py
STATUS  BY           WHERE                OWNER   STATEMENT
------  -----------  -------------------  ------  ----------------------------------------------------------------------------------------------
proved  lean         stencil_skew.py:61   jacobi  u[t + 1, i] is in bounds for every instance of u[t + 1, i] = (u[t, i - 1] + u[t, i + 1]) / 2
                                                    (stencil_skew.py:61)
proved  lean         stencil_skew.py:61   jacobi  u[t, i - 1] is in bounds for every instance of u[t + 1, i] = (u[t, i - 1] + u[t, i + 1]) / 2
                                                    (stencil_skew.py:61)
proved  lean         stencil_skew.py:61   jacobi  u[t, i + 1] is in bounds for every instance of u[t + 1, i] = (u[t, i - 1] + u[t, i + 1]) / 2
                                                    (stencil_skew.py:61)
proved  lean         stencil_skew.py:61   jacobi  distinct instances of u[t + 1, i] = (u[t, i - 1] + u[t, i + 1]) / 2 (stencil_skew.py:61) write
                                                    distinct cells of u
proved  lean         stencil_skew.py:53   jacobi  the source order runs every dependence forward in time
tested  interpreter  stencil_skew.py:53   jacobi  the traced term computes what the body computes
proved  lean         stencil_skew.py:115  jacobi  skew(jacobi.i, by=jacobi.t) renames the instances of jacobi one for one
proved  lean         stencil_skew.py:115  jacobi  the order after skew(jacobi.i, by=jacobi.t) runs every dependence of jacobi forward
proved  lean         stencil_skew.py:116  jacobi  tile(jacobi.t, jacobi.i, 8, 8) renames the instances of jacobi one for one
proved  lean         stencil_skew.py:116  jacobi  the order after tile(jacobi.t, jacobi.i, 8, 8) runs every dependence of jacobi forward

10 facts: 9 proved, 1 tested

LEAN proved all 9 facts isl decided. Lean's statements are loopty's, from its own description, not isl's results, and isl's hints were checked, not trusted. --show-lean prints the Lean.
```

and `loopty run` proves the casts of every schedule it runs:

```console
$ loopty run examples/stencil_skew.py
...
proved  lean   stencil_skew.py:115  jacobi  skew(jacobi.i, by=jacobi.t) renames the instances of jacobi one for one
proved  lean   stencil_skew.py:115  jacobi  the order after skew(jacobi.i, by=jacobi.t) runs every dependence of jacobi forward
proved  lean   stencil_skew.py:116  jacobi  tile(jacobi.t, jacobi.i, 8, 8) renames the instances of jacobi one for one
proved  lean   stencil_skew.py:116  jacobi  the order after tile(jacobi.t, jacobi.i, 8, 8) runs every dependence of jacobi forward
tested  loopy  stencil_skew.py:116  jacobi  the scheduled run of jacobi agrees with the native run to the accurac...

5 facts: 4 proved, 1 tested

LEAN proved all 4 facts isl decided. Lean's statements are loopty's, from its own description, not isl's results, and isl's hints were checked, not trusted. --show-lean prints the Lean.
```

(These transcripts are from a machine with Lean; CI runs without it, so the
documents the refresh script checks show `decided isl`.)

The Lean is one flag away, and nowhere else. `--show-lean` prints it for every
row that has some, or for the rows whose owner, id or statement contains the
text it is given:

```console
$ lanky check examples/stencil_skew.py --show-lean "u[t, i - 1]"
...
LEAN jacobi at stencil_skew.py:61: u[t, i - 1] is in bounds for every instance of u[t + 1, i] = (u[t, i - 1] + u[t, i + 1]) / 2 (stencil_skew.py:61)
  proved by Lean (omega)
    set_option autoImplicit false in
    theorem Lanky.jacobi_in_bounds_2
        (nt : Int)
        (nx : Int)
        (t : Int)
        (i : Int)
        (h0 : nt ≥ 0)
        (h1 : nx ≥ 0)
        (h2 : t + 1 < nt)
        (h3 : i > 0)
        (h4 : i + 1 < nx)
        (h5 : 0 ≤ t)
        (h6 : t < nt)
        (h7 : 0 ≤ i)
        (h8 : i < nx)
        : 0 ≤ t ∧ t < nt ∧ 0 ≤ i - 1 ∧ i - 1 < nx := by
      omega
```

`h2` to `h4` are the condition the kernel wrote, `if t + 1 < steps.size and
i > 0 and i + 1 < row.size:`, and `h5` to `h8` its two loops. The file the
source is part of replays with `lean` alone. `loopty run --show-lean` does the
same for the casts.

A refuted fact is refuted by isl, with isl's counterexample, and Lean then
proves the claim false there:

```console
$ loopty check --table tests/kernels/out_of_bounds.py
...
REFUTED shift at out_of_bounds.py:24: u[i + 1] is in bounds for every instance of v[i] = u[i + 1] (out_of_bounds.py:24)
  witness: (1,)
  cells u[i + 1] reaches are cells u has, except [a0=1] at [n=1]
  Lean confirmed the counterexample: the claim is false at n=1, i=0
```

A refuted fact is never turned into a proof. Lean checks isl's
counterexample, and a fact isl refuted with no counterexample Lean can check
(a refused bijection, say) is not offered to Lean at all. A write through a
cell read from an array, `y[perm[i]] = x[i]`, is a write of any cell to isl,
so its distinct writes are not isl's to decide: the kernel's native runs
decide them, refuting the fact with two instances that write one cell on an
input, and Lean is not asked.

A fact isl decided and Lean did not prove keeps `decided`, and a `NOT PROVED`
line under the table of `loopty check --table` names it, the parts Lean did not close, and whether Lean
ran out of time or found no proof; `--show-lean` shows what Lean said. With
`--verbose` (`loopty check --table`'s or `loopty run`'s), so does a fact loopty states
for isl alone. Lean's own words (`omega`, `decide`, its messages) appear only
under `--show-lean`.

## What each fact is, for Lean

Every fact is a universal over the sizes, the arrays a bound or a subscript
reads (a function of its indices, so `cnt[r]` is `cnt r`, an atom for `omega`
as its isl parameter is one for isl), and the loops; its hypotheses are the
domains; and its goal is the claim. A fact is stated in parts, each proved on
its own, in parallel.

| fact | one part per | the goal |
|---|---|---|
| in bounds | place the access is made over (a statement's loops, a guard's, a sum's) | the cell is a cell of the array, of its box, its ragged row or its polyhedral domain |
| in bounds, mixed subscripts | access | as above, with each index read from an array of a `Fin` sort assumed in that sort, which the type says |
| distinct writes | statement | two instances that differ write cells that differ |
| overwrites of a kernel's own array | (isl alone) | two instances that write one cell are ordered by the source |
| element sort | statement | the value written is a point of the sort |
| definedness | read | some statement wrote the cell read, before the read: a disjunction of existentials, one per writer; a write under a guard isl cannot state is no writer, since its domain is wider than where it stores |
| definedness of a substitution or a window | read of the array | the producer, or one of a window's producers (the copy and the recurrence of a triangle), stored the cell read before the read, in the program's order |
| no read sees its slot overwritten (a window) | read of the array, and pair of producers | three instances, the read, a producer's that stored the cell it reads, and a producer's that stored a different cell into the same slot after it: that one does not run before the read, in the order the steps leave; the slot is the placement, `j % 3`, or `(a, b)` for one box's triangle `R[i, a, b]` |
| a rewritten layout, by the row starts | statement that writes the offsets | where the offsets start at 0 and step by the counts, as the contract checks on entry, the value written is the value the cell holds: the induction step, its base case the contract's check |
| a rewritten layout, by induction | statement that writes the layout | the row ordering or pairwise disjoint intervals and bounds are preserved by each write, at the cells it reads |
| a declared layout | piece, or pair of pieces | every cell's address is in the buffer; two cells at one address are one cell; and every address of the buffer has a cell (an existential); at every size, `n**3 * e + (i + n * j + n**2 * k)`, as the layout writes it (below) |
| two layouts the same | pair of pieces | a cell of both is stored at one address by each, and a cell of one is a cell of the other; at every size a polynomial identity |
| the source order | pair of accesses | the source runs the pair in the order the dependence says, which is its definition |
| a cast is bijective | statement the step moves | every instance has an image (an existential), one only, and no two share one |
| a cast is monotone | dependence class, a pair of accesses (two updates of one cell, `y[cell[c, k]] += v`, are none: either order gives the sum) | two instances that touch one cell, in the source's order, keep it after every step: their time vectors compare as the source's do |
| a cast on a hardware axis (`g.*`, `l.*`) | dependence class, and a statement's sum that reads what its own instruction writes | besides the order, the two instances run on one work item of every axis: each one's loop on the axis, counted from where loopy starts it (`0`, mostly); an access that runs on every work item of an axis (a statement with no loop on it, the body of a sum on it) shares one with no other, so the two never touch one cell |
| a cast after a substitution | class of a read it computes again and a write of what it reads | the instance of the producer that stored the cell read, before or after the write in the source's order, puts the read on that side of the write after every step |
| a cast after a window | pair of accesses to one slot | two instances that touch one slot, in the order the window was taken in, keep it after every step |
| what a program's call may assume | requirement, or flat access | the claim at every point of its domain, under the hypotheses isl used (a callee's postcondition, a claim the program cites, a type the contract checks) |
| a row passed to a kernel called in a loop, or a cell read for a scalar it is passed, is in bounds | row, or cell | the row's indices are a point of the array's leading axes, at every point of the call |
| an integral argument of such a call is in its sort | argument | `0 ≤ v`, and `v < m` for `Fin[m]`, at every point of the call |
| two rows of one array passed to one call, one of them written, are apart | pair of rows | the rows' indices differ on an axis both fix, at every point of the call |
| single assignment | pair of statements that store into the array; read of the array and statement that stores into it | two instances, distinct where they are of one statement, store into cells that differ; an instance that stores the cell an instance reads runs before it, in the source order, and so is not the instance that reads it |
| a kernel's postcondition | conjunct | the conjunct at every point of its binders' domain, under what each statement stores, its value equation, with the instances isl took of the equations as hints; one about reals is stated with Mathlib's `ℝ` and closed by `linarith` |
| a cited claim, applied | (one part) | the cited claim as it was proved, and the conjuncts of the postcondition it was matched with, imply the row's statement: Lean applies the cited claim with the arrays and sizes loopty bound given by name, and each premise left is a hypothesis |
| a program's postcondition, where isl does not decide it | conjunct | the conjunct, under what each call stores (the equations that still hold when the program returns) and the claims the program cites: the arrays the claim reads unfolded into what was stored in them (`simp only`), a claim rewritten where one of its sides is, its families given as the sections of the arrays they stand for (`rw [← h n (Fr (3 * x + 0)) ... (w (3 * x + 0) e) ...]`), the sums over a literal range written out, then `ring_nf`; one about reals with Mathlib |
| a cited claim about a series, applied to the terms a kernel adds | term the kernel adds | the claim and the identities the kernel cites, as they were proved, and the claim's hypotheses at the expressions loopty bound, imply that the family at the term's order is the term: Lean rewrites the goal by the identities, then applies the claim, or rewrites by it and leaves the numerals to `norm_num`; Mathlib's, over the reals or the complex numbers |
| a postcondition of reals at its class (not isl's: `tested` by its runs) | conjunct | the conjunct within its class's tolerance, `\|a - b\| ≤ 1e-6 (\|b\| + 1)`, of the cells read as what their statements store there, sums written out and tables at their values; Mathlib's, closed by `linarith` with the bounds of each absolute value |
| an assumption of a schedule | (a hypothesis of every later cast) | |

The points of a call of a kernel inside another kernel's loop
(`loopty.ir.calls`) are the caller's loops around it and the binders of the
sums it is made inside, cut by the guards around it, as loopty wrote them
for isl; the facts of the callee's body are the caller's own, inlined, and
are stated as any statement's are. `matvec` calls `dot(A[i], x)` at every
`i`, and owes the row it passes:

```console
$ lanky check examples/calls.py --show-lean "the row passed to dot as a"
...
LEAN matvec at calls.py:100: A[i], the row passed to dot as a, is in bounds wherever dot is called at calls.py:100
  proved by Lean (omega)
    set_option autoImplicit false in
    theorem Lanky.matvec_in_bounds_4
        (m : Int)
        (i : Int)
        (h0 : m ≥ 0)
        (h1 : 0 ≤ i)
        (h2 : i < m)
        : 0 ≤ i ∧ i < m := by
      omega
```

A class two statements never form, the second statement of a program before
the first, which runs first, has a hypothesis that is `False` as written, and is closed by
`contradiction`: that a class is empty is isl's verdict too, and Lean proves
it again.

A kernel's postcondition is decided from what its statements store
(`loopty.verify.dataflow`). A cell written several times can use a `last-writer`
fact. For each selected region Lean checks the source instance and cell, that
every competing same-cell writer precedes it, and that the regions cover
every source store. The cell's final equation uses the value at that
instance. A writer bounded by a row-dependent value such as `counts[i]`
retains its native evidence until the final-writer relation can represent
the two rows' bounds independently. Other arrays in the kernel can still
carry an affine final-writer proof. The existing `single-assignment` rule
applies where no cell of an array is stored twice or read before
its store, what a statement stores is what the cell holds when the kernel
returns, so each statement is an equation about the arrays the kernel leaves,
`∀ r, 0 ≤ r → r < n → off (r + 1) = off r + cnt r`. Lean proves the
postcondition from those equations, and the `single-assignment` fact that
licenses them is a fact of its own, which Lean proves too:

```console
$ loopty check --table examples/spmv.py --show-lean "off[r + 1] == off[r] + cnt[r])"
...
proved   proved     lean         spmv.py:81   scan           no cell of off is stored twice, or read before its store
proved   proved     lean         spmv.py:71   scan           off[0] == 0 and (forall r in Fin(n). off[r + 1] == off[r] + cnt[r])
...
LEAN scan at spmv.py:71: off[0] == 0 and (forall r in Fin(n). off[r + 1] == off[r] + cnt[r])
  proved by Lean (1 part by omega; 1 part by omega, with the hypotheses taken at 1 point)
    set_option autoImplicit false in
    theorem Lanky.scan_conjunct_0 (off : Int → Int) (h0 : off 0 = 0) : off 0 = 0 := by
      omega

    set_option autoImplicit false in
    theorem Lanky.scan_conjunct_1
        (n : Int)
        (cnt : Int → Int)
        (off : Int → Int)
        (r : Int)
        (h0 : n ≥ 0)
        (h1 : 0 ≤ r)
        (h2 : r < n)
        (h3 : ∀ r_0 : Int, 0 ≤ r_0 → r_0 < n → n ≥ 0 → off (r_0 + 1) = off r_0 + cnt r_0)
        : off (r + 1) = off r + cnt r := by
      have hi0 := h3 r
      omega
```

`h3` is the value equation of the statement `off[r + 1] = off[r] + cnt[r]`:
what it stores at `r` is `off[r] + cnt[r]`,
and isl's discharge took it at `r`, the hint `have hi0 := h3 r`.

That the equations are what the kernel does is the reading of a kernel's
source order loopty and isl share (below), and the native runs test the
postcondition besides. A claim about reals is decided by isl with each
equation it cannot read an atom, the same equation at the same point being
one atom, and stated for Lean with Mathlib's reals (`LANKY_LEAN_MATHLIB`),
where `linarith` closes it; core Lean has no reals, and says so.

An equation of reals in a postcondition that rounds, a closed form the kernel
computes another way, is compared after each native run at the class of what
it reads, as the compiled run is compared with the native one
(`loopty.verify.reals`): `examples/assembly.py`'s `mass_ffc` promises `A[0, 0] ==
abs(J) / 12` and the rest of `|J| (1 + delta_jk) / 24` from FFC's 15-digit
tables, to the approx tolerance. isl reads none of it, and the runs test it.
Where its cells are stored once by statements whose sums run over concrete
bounds, Lean is shown each conjunct with the cell replaced by what the
statement stores there, the sum written out and each table read at its
value, and proves it at the tolerance with Mathlib, a proof of the term read
over the reals.

A claim a kernel cites, `@kernel(uses=[on_the_triangle])`, is applied to its
postcondition: Lean is handed the claim as it was proved, as a hypothesis,
and applies it to the claim with the arrays loopty matched to its families,
`apply h1 (p := p) (c := c) (R := R)`, so that a wrong match is a part Lean
does not prove.

A claim about a series is applied to the terms a kernel adds
(`loopty.verify.summands`): `examples/layer_potential.py`'s `single_layer` adds
`coefficient(-beta / alpha, k)`, `-(-beta / alpha)**k / k`, for `k` from 1
to 5, and `line_taylor` concludes `a(n) == -(-beta / alpha)**n / n`. Each
term is a part with the claim as a hypothesis, restated from the text the
claim's own command proved, and Lean applies it, so that a kernel whose
terms are not the claim's is a part Lean does not prove. An identity the
kernel cites is rewritten into the goal first, the kernel's way of computing
the term; the math steps of a schedule (`Schedule.rewrite`) are parts of
their own, one per claim, each restating its claim the same way.

## What isl gives Lean, which Lean checks

`omega` decides linear integer arithmetic with floor division and remainders
by numbers. What it does not do, isl does, and hands over as a hint. A hint
carries no trust: a wrong one leaves a goal `omega` cannot close, and the fact
stays `decided`.

- **The witness of an existential.** A step's map, isl's functional form of it
  (`PwMultiAff`), proves the step total: the tile's `t_outer = t // 8` and
  `t_inner = t % 8`. A read's writer, isl's `lexmax` of the instances that
  wrote its cell before it, in pieces, proves it defined: the scan's `off[r]`
  is `off[0]`'s write where `r = 0` and the row before's elsewhere, a case
  split Lean checks piece by piece.
- **Instances of a universal hypothesis.** `omega` never instantiates `∀ r,
  off (r + 1) = off r + cnt r`; the points isl's discharge took it at
  (`loopty.verify.hypotheses`) are given as `have` lines, with an equation between
  any cell they read and the claim's that is the same cell written otherwise
  (`off (q - 1 + 1) = off q`).
- **The inverse of a layout,** isl's `lexmin` of it in pieces, with `//` and
  `%` by numbers, as the witness that every address of the buffer has a
  cell: for sumpy's storage index, the centre at address 0, and at an
  address `d >= 1` the cell `a = d + 1 - 2 * ((d + 1) // 2)`, `b = 3 * ((d +
  1) // 2) - d - 1`, which is `(d + 1) % 2` and `(d + 1) // 2 - a`.
- **Case splits,** for what `omega` lacks: it has no dark or grey shadows, and
  a split by the rational bounds isl knows rescues it. None of the examples
  needs one.
- **The steps of a layout at every size,** where isl has nothing to give.
  `n * j` is an atom to `omega`, and to isl not a set it can state, so isl
  decides the layout's facts at `n` from 1 to 6 and loopty gives Lean the
  steps of a mixed radix (each index times the product of the extents nested
  inside it, as loopy's `dim_tags` make it) from the layout's own strides:
  the products that bound each digit's term, `0 ≤ n * (n - 1 - j)` by
  `Int.mul_nonneg`; for one for one, a case split on the first digit, from
  the outermost, two cells differ in; for onto, the digits of an address by
  division, `c % n`, `c // n % n` and so on, which is the inverse isl gives
  at a number, with what Lean knows of `Int.fdiv` and `Int.fmod`; and the
  arithmetic multiplied out, so each product of unknowns is one atom.
  `examples/hexahedra.py`'s DOFArray is proved so in core Lean, and its two
  layouts the same, `n**3 * e + (i + n * j + n**2 * k)` and `((e * n + k) *
  n + j) * n + i`, by multiplying out alone.
- **Counterexamples.** A refused substitution carries the producer instance
  that supplied the read. A refused window read inside a reduction carries
  the reduction indices that reach the overwritten cell. The layout checker
  recovers the cell stored outside a buffer, or the buffer address missing
  a cell. Lean checks the independently stated claim at these concrete
  values with `decide` or `omega`.


## Soundness-by-Construction & proof TCB invariants

In addition to per-fact ISL and Lean checking, Loopty enforces four structural
TCB invariants built on `lanky >= 0.18.0`:

- **Absorbing-`REFUTED` proof lattice**: `lanky.proof_ir.lattice` makes
  `REFUTED` absorbing — a refuted obligation cannot be upgraded, waived, or
  bypassed by `compile_c()` or `loopty.aot`.
- **Sealed SHA-256 `LeanProofWitness` tokens**: `LIRSchedule.parallelize_disjoint`
  accepts Lean-certified disjointness contracts only via
  `DisjointWriteContract.from_lean_witness(...)` carrying a sealed,
  compiler-generated `LeanProofWitness` bound to the SHA-256 digest of the
  compiler's own obligation (arbitrary user-authored disjointness goals are
  rejected).
- **Semantic `RankInvarianceObligation`**: Distributed MPI reductions and halo
  shifts emit `RankInvarianceObligation` checks verifying reduction
  homomorphism and rank/shift invariance rather than syntactic pattern
  matching.
- **Unified `CheckedCallGate` & vectorized `RuntimeBoundsChecker`**: Every
  compiled C, LIR, `StageBundle`, and `AOTLibrary` wrapper enforces `.assume`
  size conditions, typed index-array bounds, and vectorized multi-D/ragged
  runtime bounds checks when an `in-bounds` fact stays undecided statically.

See [Soundness, precision & numerics](verification-and-numerics.md) for
cross-stage `PrecisionBudget` propagation, compile-time cancellation linting
(`lint_numerics` / `Schedule.check_cancellation()`), and differential backend
verification (`loopty.testing.check_backends_agree`).

## What stays trusted

- The Lean kernel and `omega`'s soundness.
- The printer: loopty's description read back as lanky terms, and lanky's
  terms printed as Lean. A bug there could weaken a statement, so it is tested
  against three safeguards (`tests/test_lean_checks.py`):
  - *non-vacuity*: for every part of every fact of every example and test
    kernel, at a point isl samples, Lean proves every hypothesis of the part,
    an array given as the table of the values isl sampled, so the hypotheses
    as Lean reads them hold somewhere;
  - *mutations*: six variants of the stencil (subscripts moved, a guard
    changed, a write in place) under seven schedules (tiles, a skew, an
    interchange, a split, reversals, a wavefront), each cast stated as if isl
    had found it legal: Lean fails on exactly the dependence classes isl finds
    reversed, and on none of a legal one. Every cast the examples refuse fails
    in Lean on the class isl's pair is in, and a kernel's subscripts
    perturbed, its guard dropped or an index moved, are proved where isl
    decides them and not where isl refutes them;
  - *a differential*: every domain of every example and test kernel, and the
    cells every in-bounds fact's goal is stated over, read back from loopty's
    text, hold at exactly the points of a box where isl's set does, and
    Lean's `decide` of the printed predicate agrees with isl at points in and
    out of it.
- loopty's collectors, which isl and Lean share: the accesses a statement
  makes, the trace (the `trace-faithful` fact checks it), the source order,
  and the value equation of a statement whose array is stored once per cell,
  that what it stores is what the kernel leaves, which follows from the
  source order and the `single-assignment` fact Lean proves.
- Postcondition equality compares floating values numerically and accepts two
  NaNs in the same component. Opposite signed zeros agree. A complex value
  must agree on both components. A copy and a sign change preserve this
  equality when the copied value is NaN. Source arithmetic and branch
  comparisons execute with their usual IEEE behavior.
- Lean interprets real-valued families in Mathlib's `ℝ`. An ordered
  comparison or an application of a real theorem can depend on finiteness.
  A dataflow decision using one has its own finite-real row. The native
  postcondition keeps its execution evidence. Rounded arithmetic is compared
  at its class when the numerical claim calls for that tolerance.
- The gap between the model and the code: lowering, the operands of a sum
  the generated code computes once before it (`loopty.schedule.hoist`), loopy and the
  compiler, which the native and compiled differential covers, by sampling.

## Cost

Each part is a declaration Lean elaborates, a few milliseconds to a second.
The parts of a fact are checked at once (`LANKY_LEAN_JOBS`, up to four
sessions), within the fact's budget (`LANKY_LEAN_BUDGET`), and a part that
runs out of time leaves the fact `decided`, saying so. Every answer of Lean's
is kept, by the hash of the Lean version and the declaration with its theorem's
name taken out (`LANKY_LEAN_PROOF_CACHE`, `off` for none), so two parts that
state the same thing are asked once and a file checked again reads them
back: the stencil's ledger takes 2.5 s the first time on the machine the
coverage report ran on, and 1.3 s the next, against 0.6 s without Lean; the
slowest example, `travel.py`, 8.5 s, 4.4 s and 2.1 s.
A check whose every answer is in the cache starts no Lean at all (lanky
#118), a lanky claim's attempts and the parts about reals included: the
cache is keyed by the version a session would run, and with Mathlib by the
project's toolchain and Mathlib revision, which lanky reads without starting
one, so a warm check costs what a check without Lean does. `LANKY_LEAN_DISABLE=1` turns Lean off, and the ledger reads `decided` as
before.

The REPL keeps every command it is sent until it stops, so a session starts
it again once it has grown by `LANKY_LEAN_SESSION_MEMORY` MiB (512 by
default). The checks of one process share their sessions, at most
`LANKY_LEAN_JOBS` core Lean REPLs and `LANKY_LEAN_MATHLIB_JOBS` (two by
default) Mathlib ones, and each test module closes its oracle, so the
Lean-marked tests with Mathlib run with four jobs in 8 GB of memory:
`LANKY_LEAN_MATHLIB=~/mathlib LANKY_LEAN_JOBS=4 python -m pytest -m lean`. A cast is stated with one variable per loop that its steps keep or
permute, not a copy per step, so such steps add no variables to Lean's goal
(a split or a tile still adds the loops it makes), and two rows whose steps
move nothing a class compares print the same parts, which the proof cache
answers once.

## Coverage

`scripts/lean_coverage.py` offers every fact isl decides about every example
and test kernel to Lean, the casts each file's `rejected*` functions refuse
included, from an empty proof cache. The tool also offers Lean program
postconditions stated from what the calls store. Their table gives the
program's incoming evidence, the result with the available Lean project
and the time. The following recorded run on Lean v4.29.1 measured the isl
facts. Each file's time covers all its facts and each part's time covers
one declaration.

Of 1710 facts isl decides in 34 files (12 of them a claim a kernel cites, applied to what isl decided), Lean proved 1644; 28 stay decided; 37 refuted facts have their negation proved at isl's counterexample; 1 refuted facts are stated for isl only. 573 more facts are not isl's to decide (by type, tested, assumed).

Not all of them are equally hard. The 206 `ordering` facts, that the source
order runs every dependence forward, hold by the definition of a dependence
(two instances that touch one cell, which the source runs in that order), and
Lean's proof of them checks only that the printer states the source order the
same way twice. The others are claims isl could get wrong. The first file's
time includes starting Lean.

| file | isl facts | proved | decided, not proved | refuted, negation proved | Lean time |
|---|---:|---:|---:|---:|---:|
| `examples/advection.py` | 176 | 172 | 0 | 3 | 29.4 s |
| `examples/assembly.py` | 38 | 38 | 0 | 0 | 3.7 s |
| `examples/calls.py` | 44 | 44 | 0 | 0 | 1.9 s |
| `examples/composition.py` | 10 | 10 | 0 | 0 | 0.4 s |
| `examples/fusion.py` | 18 | 16 | 0 | 2 | 0.8 s |
| `examples/hexahedra.py` | 123 | 121 | 0 | 2 | 30.4 s |
| `examples/l2p.py` | 46 | 41 | 3 | 2 | 8.3 s |
| `examples/layer_potential.py` | 33 | 31 | 2 | 0 | 3.3 s |
| `examples/p2p.py` | 17 | 17 | 0 | 0 | 1.3 s |
| `examples/pairs.py` | 14 | 14 | 0 | 0 | 1.0 s |
| `examples/quadrature.py` | 12 | 12 | 0 | 0 | 1.5 s |
| `examples/reshape_layouts.py` | 16 | 16 | 0 | 0 | 1.5 s |
| `examples/spmv.py` | 18 | 18 | 0 | 0 | 0.9 s |
| `examples/stencil_skew.py` | 10 | 9 | 0 | 1 | 2.0 s |
| `examples/storage_layouts.py` | 18 | 18 | 0 | 0 | 2.7 s |
| `examples/sum_factorization.py` | 16 | 15 | 0 | 1 | 1.7 s |
| `examples/taylor_reconstruction.py` | 14 | 11 | 2 | 1 | 2.0 s |
| `examples/travel.py` | 53 | 53 | 0 | 0 | 4.5 s |
| `examples/wavefront_acoustic.py` | 24 | 21 | 0 | 3 | 8.2 s |
| `tests/kernels/axpy.py` | 4 | 4 | 0 | 0 | 0.1 s |
| `tests/kernels/calls.py` | 151 | 144 | 0 | 7 | 9.8 s |
| `tests/kernels/dataflow.py` | 247 | 231 | 16 | 0 | 14.6 s |
| `tests/kernels/domains.py` | 90 | 89 | 0 | 1 | 5.7 s |
| `tests/kernels/out_of_bounds.py` | 4 | 3 | 0 | 1 | 0.2 s |
| `tests/kernels/program_domains.py` | 15 | 15 | 0 | 0 | 1.2 s |
| `tests/kernels/program_posts.py` | 41 | 40 | 1 | 0 | 2.7 s |
| `tests/kernels/reals.py` | 26 | 25 | 1 | 0 | 0.6 s |
| `tests/kernels/series.py` | 27 | 24 | 3 | 0 | 0.8 s |
| `tests/kernels/spmv_min.py` | 16 | 16 | 0 | 0 | 0.0 s |
| `tests/kernels/stencil.py` | 5 | 5 | 0 | 0 | 0.0 s |
| `tests/kernels/travel.py` | 70 | 69 | 0 | 1 | 2.9 s |
| `tests/kernels/travel_wrong.py` | 194 | 187 | 0 | 7 | 21.0 s |
| `tests/kernels/upstream.py` | 11 | 11 | 0 | 0 | 0.2 s |
| `tests/kernels/windows.py` | 109 | 104 | 0 | 5 | 12.0 s |

By kind:

| kind | isl facts | proved | decided, not proved | refuted, negation proved | parts | median s per part | slowest part |
|---|---:|---:|---:|---:|---:|---:|---:|
| argument | 2 | 1 | 0 | 1 | 1 | 0.045 | 0.04 s |
| bijective | 53 | 53 | 0 | 0 | 240 | 0.086 | 0.53 s |
| by-theorem | 12 | 1 | 11 | 0 | 1 | 0.205 | 0.20 s |
| definedness | 95 | 95 | 0 | 0 | 172 | 0.075 | 0.45 s |
| disjoint-writes | 264 | 262 | 0 | 1 | 262 | 0.015 | 0.20 s |
| distinct-arguments | 2 | 1 | 0 | 1 | 1 | 0.043 | 0.04 s |
| element-sort | 28 | 20 | 0 | 8 | 20 | 0.054 | 0.10 s |
| in-bounds | 786 | 781 | 0 | 5 | 964 | 0.067 | 1.14 s |
| layout | 6 | 6 | 0 | 0 | 12 | 0.133 | 11.69 s |
| layout-in-bounds | 7 | 7 | 0 | 0 | 9 | 0.141 | 0.51 s |
| layout-one-for-one | 7 | 7 | 0 | 0 | 11 | 0.138 | 4.40 s |
| layout-onto | 7 | 7 | 0 | 0 | 7 | 0.281 | 2.01 s |
| layout-same | 3 | 3 | 0 | 0 | 5 | 0.133 | 0.17 s |
| monotone | 68 | 53 | 0 | 15 | 457 | 0.101 | 0.60 s |
| no-clobber | 24 | 18 | 0 | 6 | 62 | 0.153 | 0.62 s |
| ordering | 206 | 206 | 0 | 0 | 569 | 0.018 | 0.17 s |
| postcondition | 48 | 31 | 17 | 0 | 49 | 0.081 | 0.28 s |
| requirement | 16 | 16 | 0 | 0 | 16 | 0.092 | 0.36 s |
| single-assignment | 76 | 76 | 0 | 0 | 191 | 0.027 | 0.10 s |

Every fact Lean did not prove, and why:

- `examples/advection.py`, lift_on_faces: two updates of lift_on_faces.rhs that run at the same time after tag({lift_on_faces.e: 'g.0', lift_on_faces.a: 'l.1', lift_on_faces.b: 'l.0'}) update distinct cells. the updates a step runs at the same time are read off its order and its work items, from sets isl computes, which loopty states for isl only
- `examples/l2p.py`, unpack: (forall i in Fin(nb). C[i, 0, 0] == coeffs[i, 0]) and (forall i in Fin(nb), a in Nat, b in Nat where a < 2 and a + b >= 1 and a + b <= 10. C[i, a, b] == coeffs[i, 2*(a + b) - 1 + a]). the claim is about real numbers, which core Lean does not have; where Mathlib is (LANKY_LEAN_MATHLIB), Lean checks it
- `examples/l2p.py`, reconstruct: (forall i in Fin(nb), a in Nat, b in Nat where a < 2 and a + b <= 10. R[i, a, b] == C[i, a, b]) and (forall i in Fin(nb), a in Nat, b in Nat where a + b + 2 <= 10. R[i, a + 2, b] == -R[i, a, b + 2]). the claim is about real numbers, which core Lean does not have; where Mathlib is (LANKY_LEAN_MATHLIB), Lean checks it
- `examples/l2p.py`, reconstruct: by on_every_triangle, for every D with pde and stored: forall i in Fin(nb), a in Nat, b in Nat where a + b <= 10. R[i, a, b] == D[i, a, b]. the claim is about real numbers, which core Lean does not have; where Mathlib is (LANKY_LEAN_MATHLIB), Lean checks it
- `examples/layer_potential.py`, single_layer: single_layer adds line_taylor's a(n) for n in 1..5, under away_from_zero, for every a with first_term and ode, read over the complex numbers. the claim is about real numbers, which core Lean does not have; where Mathlib is (LANKY_LEAN_MATHLIB), Lean checks it
- `examples/layer_potential.py`, double_layer: double_layer adds reciprocal_taylor's b(n) for n in 0..5, under away_from_zero, for every b with first_term and ode, read over the complex numbers. the claim is about real numbers, which core Lean does not have; where Mathlib is (LANKY_LEAN_MATHLIB), Lean checks it
- `examples/taylor_reconstruction.py`, reconstruct: (forall a in Fin(p + 1), b in Fin(p + 1) where a < 2 and a + b <= p. R[a, b] == c[a, b]) and (forall a in Fin(p + 1), b in Fin(p + 1) where a + b + 2 <= p. R[a + 2, b] == -R[a, b + 2]). the claim is about real numbers, which core Lean does not have; where Mathlib is (LANKY_LEAN_MATHLIB), Lean checks it
- `examples/taylor_reconstruction.py`, reconstruct: by on_the_triangle, for every D with pde and stored: forall a in Fin(p + 1), b in Fin(p + 1) where a + b <= p. R[a, b] == D(a)(b). the claim is about real numbers, which core Lean does not have; where Mathlib is (LANKY_LEAN_MATHLIB), Lean checks it
- `tests/kernels/dataflow.py`, triangle: (forall a in Fin(p + 1), b in Fin(p + 1) where a < 2 and a + b <= p. R[a, b] == c[a, b]) and (forall a in Fin(p + 1), b in Fin(p + 1) where a + b + 2 <= p. R[a + 2, b] == -R[a, b + 2]). the claim is about real numbers, which core Lean does not have; where Mathlib is (LANKY_LEAN_MATHLIB), Lean checks it
- `tests/kernels/dataflow.py`, reconstruct: (forall a in Fin(p + 1), b in Fin(p + 1) where a < 2 and a + b <= p. R[a, b] == c[a, b]) and (forall a in Fin(p + 1), b in Fin(p + 1) where a + b + 2 <= p. R[a + 2, b] == -R[a, b + 2]). the claim is about real numbers, which core Lean does not have; where Mathlib is (LANKY_LEAN_MATHLIB), Lean checks it
- `tests/kernels/dataflow.py`, reconstruct: by on_the_triangle, for every D with pde and stored: forall a in Fin(p + 1), b in Fin(p + 1) where a + b <= p. R[a, b] == D(a)(b). the claim is about real numbers, which core Lean does not have; where Mathlib is (LANKY_LEAN_MATHLIB), Lean checks it
- `tests/kernels/dataflow.py`, off_by_one: (forall a in Fin(p + 1), b in Fin(p + 1) where a < 2 and a + b <= p. R[a, b] == c[a, b]) and (forall a in Fin(p + 1), b in Fin(p + 1) where a + b + 2 <= p. R[a + 2, b] == -R[a, b + 1]). the claim is about real numbers, which core Lean does not have; where Mathlib is (LANKY_LEAN_MATHLIB), Lean checks it
- `tests/kernels/dataflow.py`, scaled: forall i in Fin(n). R[i] == c[i]*0.1. the claim is about real numbers, which core Lean does not have; where Mathlib is (LANKY_LEAN_MATHLIB), Lean checks it
- `tests/kernels/dataflow.py`, summed: forall i in Fin(n). s[i] == a[i] + b[i]. the claim is about real numbers, which core Lean does not have; where Mathlib is (LANKY_LEAN_MATHLIB), Lean checks it
- `tests/kernels/dataflow.py`, fill: forall i in Fin(n). R[i] == s. the claim is about real numbers, which core Lean does not have; where Mathlib is (LANKY_LEAN_MATHLIB), Lean checks it
- `tests/kernels/dataflow.py`, copy64: forall i in Fin(n). R[i] == c[i]. the claim is about real numbers, which core Lean does not have; where Mathlib is (LANKY_LEAN_MATHLIB), Lean checks it
- `tests/kernels/dataflow.py`, copy64: by copied: forall i in Fin(n). -R[i] == -c[i]. the claim is about real numbers, which core Lean does not have; where Mathlib is (LANKY_LEAN_MATHLIB), Lean checks it
- `tests/kernels/dataflow.py`, ones: forall i in Fin(n). R[i] == c[i]. the claim is about real numbers, which core Lean does not have; where Mathlib is (LANKY_LEAN_MATHLIB), Lean checks it
- `tests/kernels/dataflow.py`, fill_real: forall i in Fin(n). R[i] == s. the claim is about real numbers, which core Lean does not have; where Mathlib is (LANKY_LEAN_MATHLIB), Lean checks it
- `tests/kernels/dataflow.py`, fill_real: by constant_table: forall i in Fin(n), j in Fin(n). R[i] == R[j]. the claim is about real numbers, which core Lean does not have; where Mathlib is (LANKY_LEAN_MATHLIB), Lean checks it
- `tests/kernels/dataflow.py`, fill_agrees: (forall i in Fin(n). R[i] == s) and (forall i in Fin(n), j in Fin(n). R[i] == R[j]). the claim is about real numbers, which core Lean does not have; where Mathlib is (LANKY_LEAN_MATHLIB), Lean checks it
- `tests/kernels/dataflow.py`, fill_shifted: forall i in Fin(n). R[i] == s + 0.1. the claim is about real numbers, which core Lean does not have; where Mathlib is (LANKY_LEAN_MATHLIB), Lean checks it
- `tests/kernels/dataflow.py`, reconstruct_under: (forall a in Fin(p + 1), b in Fin(p + 1) where a < 2 and a + b <= p. R[a, b] == c[a, b]) and (forall a in Fin(p + 1), b in Fin(p + 1) where a + b + 2 <= p. R[a + 2, b] == -R[a, b + 2]). the claim is about real numbers, which core Lean does not have; where Mathlib is (LANKY_LEAN_MATHLIB), Lean checks it
- `tests/kernels/dataflow.py`, reconstruct_under: by on_the_triangle_of_a_harmonic_table under harmonic, for every D with stored: forall a in Fin(p + 1), b in Fin(p + 1) where a + b <= p. R[a, b] == D(a)(b). the claim is about real numbers, which core Lean does not have; where Mathlib is (LANKY_LEAN_MATHLIB), Lean checks it
- `tests/kernels/program_posts.py`, last_wins: forall i in Fin(n). c[i] == a[i] + b[i]. the claim is about real numbers, which core Lean does not have; where Mathlib is (LANKY_LEAN_MATHLIB), Lean checks it
- `tests/kernels/reals.py`, copied: forall i in Fin(n). y[i] == -x[i]. the claim is about real numbers, which core Lean does not have; where Mathlib is (LANKY_LEAN_MATHLIB), Lean checks it
- `tests/kernels/series.py`, power_sum: power_sum adds halves's c(n) for n in 0..3, for every c with first and step, read over the reals. the claim is about real numbers, which core Lean does not have; where Mathlib is (LANKY_LEAN_MATHLIB), Lean checks it
- `tests/kernels/series.py`, tail_sum: tail_sum adds from_one's c(n) for n in 1..3, for every c with first and step, read over the reals. the claim is about real numbers, which core Lean does not have; where Mathlib is (LANKY_LEAN_MATHLIB), Lean checks it
- `tests/kernels/series.py`, premised_sum: premised_sum adds halves's c(n) for n in 0..3, for every c with first, step and halved_from_zero's nonnegative, read over the reals. the claim is about real numbers, which core Lean does not have; where Mathlib is (LANKY_LEAN_MATHLIB), Lean checks it

Lean proved every other fact isl decides: every `single-assignment` fact and
every postcondition over integers, a program's postcondition decided from
what its calls store, a window's `no-clobber`, a substitution's
`definedness` and the casts after it, a rewritten layout's facts and a
declared layout's, the layouts at every order among them, the casts of an
assembly whose updates of one node need no order, a device cast's work
items, and what a kernel called inside another's loop owes there (its rows
in bounds, its integral scalars in their sorts, two rows of one array
apart), among them; a called kernel's statements are the caller's, so a
window over them and the updates of a called kernel are stated as any
statement's are (`tests/kernels/calls.py`). The 28 it did not are the claims
about reals above, which core Lean has no words for. The 37 refuted facts
are the casts and windows the files refuse on purpose (a window of two cells
of the Burgers flux, inlined or not, one of three for a reader three cells
back, a step after the window past the slot it reads, the loop run backwards
after it, one row of a box's triangle, the reconstruction's interchange, the
flagship's interchange and its window of one row, `examples/l2p.py`, the
passes of `examples/hexahedra.py` fused one loop deeper than they allow,
written two ways, and the upwind flux and the volume term of
`examples/advection.py` fused three ways) and the claims the test kernels
make false on purpose, and Lean proved each false at isl's counterexample.
One more is refused for isl alone: `examples/advection.py`'s lift onto the
face nodes without atomics, whose two updates of one cell at the same time
loopty states for isl only (see below).

With Mathlib (`LANKY_LEAN_MATHLIB`), the 26 claims about reals,
postconditions and the claims applied to them, the terms a kernel adds
among them, are proved too: 1661 proved, none left decided, and the same 37
refuted facts proved false. The slowest part about reals is a claim's
application to the terms a kernel adds, 2.01 s, and a postcondition's,
1.22 s.

## What stays isl's

Facts loopty states for isl alone, from sets isl computes, which Lean is not
asked about, and claims core Lean has no words for; each says so with
`--verbose`, and the coverage report lists them.

- **A claim about reals, in core Lean:** a kernel's postcondition over a
  `Real` array, and a claim applied to it, are stated with Mathlib's `ℝ`;
  without Mathlib they stay `decided`, saying why, and with it Lean proves
  them. Copies compare paired NaNs by component in the native postcondition.
- **Updates through an input index.** When two simultaneous updates select
  the same cell through an array such as `node[i]`, the native trace records
  the input, cell, and source instances. Lean checks the affine case separately.
  For two distinct updating instances that select the same affine cell, their
  ordered time coordinates must differ and each hardware axis must give them
  the same work item. The theorem follows the original assignments through the
  recorded step maps, including preceding splits. An `ilp` or `vec` refusal
  can therefore be independently confirmed at the two instances isl reported.
  The casts of a schedule
  with updates are stated for Lean without the classes of two updates of one
  cell, which need no order; `examples/assembly.py` has them all proved, and
  so has `tests/kernels/windows.py` a split after a window whose reader is a
  scatter-add, `y[node[i]] += ...`: the window's classes, and none of two
  updates.
- **Affine projections requiring an existential witness.** When a statement
  runs in a subset of a map's loops, Loopty can retain the original
  conjuncts on those coordinates if zero on the discarded coordinates
  satisfies all remaining conjuncts at every size. A tile has this property,
  so Lean checks its projected split and subsequent casts. Other projected
  maps can stay `decided isl` when the discarded constraints need a witness.

### Binary64 roundoff on bounded inputs

A real postcondition can also have a `binary64-postcondition` row. For
example, this guard bounds every input to a mean computed with a table of
rounded thirds.

```python
@kernel
def bounded_thirds(x: Arr[Fin[3], Real], y: Arr[Fin[1], Real]) -> (
    ~((abs(x[0]) <= 1) & (abs(x[1]) <= 1) & (abs(x[2]) <= 1))
    | (y[0] == (x[0] + x[1] + x[2]) / 3)
):
    y[0] = reduce_sum(W[q] * x[q] for q in W.dom)
```

With each entry of `W` equal to `0.333333333333333`, the absolute residual
is below `2e-15` for every binary64 input in that box. This is smaller than
the `approx` allowance even under cancellation. The forward analysis accounts
for arithmetic in the writer and the expression being compared, including
the last subtraction in the tolerance test. It records each intermediate's
magnitude and rounding error, or the exact binary64 value of a constant
operation. Mathlib can replay the final residual inequality. The Python
postcondition keeps its native evidence and the trace comparison.

The model uses the traced order, round-to-nearest, and gradual underflow.
It accepts addition, subtraction, multiplication, absolute value, and division
by a nonzero binary64 literal. A guarded input range must cover every scalar
or concrete array cell read. The closed form of each of the nine FFC mass
entries has such a bound when all six input coordinates lie in `[-1, 1]`.
The unbounded example keeps its real-arithmetic proof, since large finite
coordinates can overflow during the determinant computation.
