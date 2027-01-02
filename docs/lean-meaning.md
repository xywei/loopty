# What the Lean checker checks

A schedule changes the order of a kernel's work. The result must not change.
The files in [`verified/`](../verified/README.md) state this in Lean and prove it:
if the checker accepts a reordering, both kernels leave the same numbers in
memory.

This page says what that sentence covers, which definitions you have to agree
with, and what is outside. [isl decides, Lean checks](lean-checks.md) is about the
separate facts in a kernel's ledger. [The right value](right-values.md) uses the same
meaning to prove what a small kernel has to return.

The checker works at one size, on the kernels written out in `verified/`.
`schedule.certify()` asks Lean about a schedule of yours, [for every size at
once](#a-schedule-for-every-size).

## One example

This kernel multiplies a matrix by a vector, one row after another.

```python
@kernel
def matvec(A: Arr[Fin[m], Fin[n], Real], x: Arr[Fin[n], Real], y: Arr[Fin[m], Real]):
    for i in y.dom:
        y[i] = reduce_sum(A[i, j] * x[j] for j in x.dom)
```

Lean sees the sum as repeated updates of a scratch cell that belongs to row `i`:

```text
for i in 0..m-1:
    total[i] = 0
    for j in 0..n-1:
        total[i] = total[i] + A[i, j] * x[j]
    y[i] = total[i]
```

Suppose a schedule wants to go through the columns, and to treat all rows of a
column in parallel:

```text
parallel for i:  total[i] = 0
for j in 0..n-1:
    parallel for i:  total[i] = total[i] + A[i, j] * x[j]
parallel for i:  y[i] = total[i]
```

One run of one statement is an *instance*. With `m = 2` and `n = 2` both programs
have eight: two that clear, four that add, two that store. The checker asks two
questions.

1. **Are they the same instances?** Each instance of one program must occur once in
   the other, with the same reads, the same operations and the same cell written.
2. **Do conflicting pairs keep their order?** Two instances conflict when they touch
   a common cell and at least one of them writes it. For row 0 the clear, the two
   additions and the store all touch `total[0]`, so these four must keep their
   order. Rows 0 and 1 share only `x`, which nobody writes, so their order is free.

Both answers are yes, and the checker accepts. It refuses these:

| Change | Why |
| --- | --- |
| The columns run from last to first | The additions to `total[0]` swap. In floating point the sum may differ. |
| The clear is left out | An instance is missing. |
| `x[j + 1]` is read in place of `x[j]` | An instance reads another cell. |

[`Examples.lean`](../verified/Examples.lean) has this example, a stencil in time, a
triangular loop with a scratch row that is filled again and again, and the Taylor
reconstruction as Loopty schedules it. Each comes with wrong versions that are
refused.

## What is proved

The main theorem is about two lists of instances:

```lean
theorem same_memory (I : Interp V) (l₁ l₂ : List Event) (m : Mem V)
    (nodup : l₁.Nodup) (perm : l₁.Perm l₂)
    (order : ∀ x y, Precedes l₁ x y → Conflict x y → Precedes l₂ x y) :
    runEvents I l₁ m = runEvents I l₂ m
```

In words: take two lists with the same instances, none of them twice. If every
conflicting pair stands in the same order in both, then running either list ends in
the same memory. This holds for every starting memory `m`. It also holds for every
meaning `I` of the operations. Lean does not know what `+` does, only that it gives
the same result for the same inputs. So the theorem holds for `float32` as well as
for exact numbers, because no operation is regrouped.

The checker's theorem follows from it:

```lean
theorem check_sound {source target : Kernel} {e : Env} (h : check source target e = true)
    (I : Interp V) {l : List (Time × Event)} (hl : Linearisation target.code e l)
    {m m' : Mem V} (hm : source.Agree m m') :
    source.Agree (runAll I l m) (source.code.exec I e m')
```

- `e` holds the sizes. `check` works at the sizes it is given.
- `l` is **any** order in which the target may run. A parallel loop allows many
  orders, and the theorem covers all of them.
- `Agree` compares every cell except those of scratch arrays. The two runs may start
  with different contents in scratch, since the checker also makes sure that each
  scratch cell is written before it is read.

There is a version for all sizes at once, `Legal.same_memory`. Its conditions are
linear facts about integers. `waves_legal` proves them for the stencil for every `n`
and every number of steps. That proof is written by hand. For a schedule they are
proved by machine, as the next section says.

Lean's kernel evaluates `check` itself. No compiled code is trusted, no proof is left
open, and CI tests that the theorems rest only on Lean's three standard axioms.

## A schedule, for every size

```python
schedule = Schedule(matmul).tile(matmul.loops.i, matmul.loops.k, 8, 4)
result = schedule.certify()

result.certified        # True where Lean proved every step
print(result)           # one line for each step, with the reason where it is not
print(result.certificate)
```

The last line prints what was proved, in words:

```text
tile(matmul.i, matmul.k, 8, 4)
  S0 at i = 8*i_outer + i_inner, k = 4*k_outer + k_inner, j = j
  C: S0, then S0: kept by k_outer, k_inner
```

The first line is the map: which old instance each new one runs. The second is the
reason the order is kept: of two updates of one cell of `C`, the loop `k_outer` or the
loop `k_inner` runs the right one first.

A certificate is made in three steps.

1. Every step of a schedule leaves a record of where its statements come from. The
   certificate is written from that record: the old and the new program, the map from
   new to old instances, its inverse, a case for each piece, and for each two
   statements with an array in common the loops that keep their order. isl finds the
   inverse and the loops.
2. [`Certificate.lean`](../verified/Certificate.lean) turns this into linear statements
   about integers, with the sizes left open. Each new instance is an old one and
   computes the same. Each old instance still runs, and runs once. Each pair that
   conflicts keeps its order. `Certificate.reorders_sound` proves that these are enough.
3. Lean's `omega` proves the statements one by one.

So isl proposes and Lean decides. A map with one number changed, a reason given for
another pair, or a piece of the map left out leaves a false statement, and Lean names it.
[`test_certificate.py`](../tests/test_certificate.py) makes such changes after isl is done.

The theorem that Lean ends with has this form. `source` and `target` are the two
programs, and `given` says that the sizes are not negative and what `require` and
`schedule.assume` say of them.

```lean
theorem same_memory {e : Env} (sizes : e.length = certificate.sizes)
    (given : certificate.given.eval e = true) {V : Type} (I : Interp V)
    {l : List (Time × Event)} (runs : Linearisation target e l) (m : Mem V) :
    runAll I l m = source.exec I e m
```

Nothing is regrouped, so it holds for floating point as it does for exact numbers.

Two kinds of steps do more than reorder, and have a weaker theorem,
`Certificate.same_memory_but`:

- **A sum written out or added up in another order.** `expand_reduction` adds the terms
  up where the sum is stored. For `y[i] = sum(...)` the additions stay as they were, and
  the theorem asks that a value stored in `y` is the same as one stored in the old
  accumulator, which holds where both have one type. For `y[i] += sum(...)`, and where
  a later step moves the terms, the additions change places. Then the theorem holds for
  every `+` that is associative and commutative, has 0, and is stored without rounding.
  **That is a claim about exact arithmetic.** A `float32` or `float64` sum may round
  otherwise, and the report says so at the step:

  ```text
  split(matvec.j, 4).interchange(matvec.j.inner, matvec.j.outer): certified in exact
  arithmetic, since the sum in y is regrouped; in floating point it may round otherwise
  ```

  Two additions to one cell still run one after the other, in either order. Lean proves
  that too, so none of them is lost.
- **Zeros left out.** `Arr.zeros_like` fills an array of a program, and Loopty drops the
  fill where no read sees a zero. The certificate names, for each read, a store that ran
  after the last fill before the read.
- **Atomic sum updates.** `atomic` lets two updates `y[...] += term` of one cell run in
  parallel. Lean proves `same_memory_but` in exact arithmetic (associative, commutative
  addition with zero and unrounded stores), and still proves race-freedom for every
  non-atomic conflict.

Two additional all-size theorems cover steps that change storage or lift a kernel:

- **Contracting and renaming storage ([`Remap.lean`](../verified/Remap.lean)).**
  `contract` maps a scratch array's indices into a smaller window (such as `y[i]` to
  `y[0]` or `y[i % 2]`), and `rename` expands a scratch array along an enclosing loop or
  splits disjoint write groups into separate arrays. `RemapCert.same_memory` is
  Lean-proved for all sizes: every remapped read names its source write (or initial
  memory) with Lean's `omega` proving no intervening clobber in either program, and any
  write moved out of a caller-visible array is overwritten later by an unmoved write.
  Nothing is regrouped, so bit-for-bit equality holds in floating point as well.
- **Batching ([`Batch.lean`](../verified/Batch.lean)).** `batch` lifts a kernel over a
  new batch axis `0 <= b < B` (symbolic or literal, trailing or leading layout).
  `BatchCert.same_memory` is Lean-proved for all sizes and batch extents: every lane `b`
  runs the exact unbatched kernel on its own memory slice, and shared or out-of-range
  cells are untouched.

The result is then compared in every array but the ones named here: the accumulators of
the sums, and the arrays that lost their zeros. No caller sees either.

Each step has one of four verdicts:

| Verdict | Meaning |
| --- | --- |
| `certified` | Lean proved it for every size. |
| `refused` | Lean did not prove the certificate. The reason names what is missing. |
| `not certified` | No rule covers the step, or Lean's syntax cannot say the kernel. |
| `not checked` | There is no `lean` on the path, or it did not finish. |

[The table below](#every-transform) says which steps have a rule. A parallel loop has to
be right without barriers. Also not certified are a step that changes the loop of a sum
that is not written out, a sum whose skipped terms `expand_reduction` adds as zeros, and
a fusion of kernels or another step that makes a kernel which computes something else.
Such a kernel says what it is derived from, not which instances it runs.

Lean stops at a count of its own steps, its heartbeats, and the reason then says that it
used them up. That is the same on every machine. The seconds `certify(timeout=...)` allows
are a last resort, and what they stop reads `timed out (machine-dependent)`: a faster
machine may certify it.

Lean takes a few seconds for a kernel with one or two statements, and up to a minute or
more for ten. Only `certify()` starts it, so a build takes as long as before. The first
call also compiles the theorems, once for each version of Lean.

[`scripts/certify_sweep.py`](../scripts/certify_sweep.py) certifies a tile, an
interchange, a fusion or a sum written out of every kernel of the standard library, the
examples and the test kernels, and counts the verdicts. It runs once a week in CI, and by
hand. It fails where Lean refuses a schedule that Loopty took, or where fewer are
certified than before.

You still trust two things: that the Lean programs say what the kernel and its schedule
mean, and that the generated code runs the schedule. The first is [tested](#what-is-tested-not-proved)
for kernels, and at one size for a tiled one. For plain C the second is compared, see
[below](#the-generated-c-read-back).

### Every transform

*Certified*: `certify` covers the step. *Tested only*: no rule covers it, and random
kernels are run before and after it and [compared](../tests/soundness). *Not covered*:
neither, because it needs a CUDA device. A test keeps this table and the code the same.

| Transform | Status | Why, or what to know |
| --- | --- | --- |
| `affine` | certified | for all sizes |
| `alias_scratchpads` | tested only | it puts values in other cells |
| `apply_preset` | tested only | it applies a preset of schedule and LIR steps; individual loop steps are certified when enabled |
| `assume` | certified | what is assumed is a premise of the theorem |
| `atomic` | certified | concurrent updates of one sum cell: Lean-proved in exact arithmetic |
| `auto_tile` | certified | as the `split`, `tile`, `parallel` and `simd` it takes; not where it takes `pack` |
| `batch` | certified | per-lane equivalence and untouched shared/out-of-range cells for all sizes and batch extents |
| `beside` | tested only | it runs calls at the same time in groups of their own |
| `cache_local` | tested only | it puts values in other cells |
| `cache_private` | tested only | it puts values in other cells |
| `chunk_ragged` | tested only | it transforms an enclosing LIR loop nest outside the Lean syntax |
| `contract` | certified | Lean-proved value flow and no-clobber on contracted scratch cells for all sizes |
| `double_buffer` | tested only | it double-buffers a staged region inside an enclosing LIR loop nest |
| `equilibrate_edges` | tested only | it rescales inter-stage buffers and tables across a multi-stage schedule |
| `expand_reduction` | certified | a sum added to what is there is regrouped: exact arithmetic |
| `fast_path` | tested only | it makes several programs and a check that chooses one |
| `fission` | tested only | it transforms an enclosing LIR loop nest outside the Lean syntax |
| `fold_symmetric` | tested only | it computes with other operations |
| `fuse` | certified | the zeros of an array that no read sees are left out |
| `fuse_stages` | certified | as `fuse` and `contract`; not where a parallel loop wraps private contracted storage or `alias_shared` |
| `hoist_invariant` | tested only | it transforms an enclosing LIR loop nest outside the Lean syntax |
| `implement` | tested only | it computes with other operations |
| `interchange` | certified | a sum whose terms change places: exact arithmetic |
| `materialize` | tested only | it puts values in other cells |
| `mma_tile` | not covered | it asks for a CUDA instruction that the Lean syntax does not have |
| `offset` | tested only | it computes with other operations; compared within a bound |
| `on_groups` | certified | without barriers |
| `on_items` | certified | without barriers |
| `on_region` | tested only | it transforms a named region inside an enclosing LIR loop nest |
| `optimize_lir` | tested only | it optimizes lowered LIR instructions outside the Lean syntax |
| `overlap_comm` | tested only | it overlaps communication and compute across an enclosing LIR loop nest |
| `pack` | tested only | it puts values in other cells |
| `parallel` | certified | without barriers |
| `parallel_for` | certified | as `split`, `on_groups` and `on_items`; not where the size is chosen at the launch |
| `parallel_reduce` | tested only | it adds up the parts of a sum on their own |
| `parallelize` | certified | without barriers (alias of `parallel`) |
| `parallelize_disjoint` | tested only | it parallelizes an enclosing LIR loop under a Lanky disjointness contract |
| `precision` | tested only | it computes with other types |
| `precompute` | tested only | it computes with other operations |
| `prioritize` | certified | as `interchange` |
| `propagate_layouts` | tested only | it puts values in other cells across a multi-stage schedule |
| `prune_dead_slices` | tested only | it leaves out slices that no output needs across a multi-stage schedule |
| `quantize` | tested only | it computes with other operations; compared within a bound |
| `quantize_storage` | tested only | it computes with other operations, on rounded numbers |
| `realize` | tested only | it computes with other operations |
| `rename` | certified | Lean-proved value flow for privatized scratch arrays and split write groups for all sizes |
| `reorder` | certified | as `interchange` |
| `retarget` | certified | the same steps for another target |
| `rewrite` | tested only | it computes with other operations |
| `ring_buffer` | tested only | it puts values in other cells |
| `running` | tested only | it computes with other operations |
| `scale_output` | tested only | it computes with other operations (output post-scale, accumulate, or cast) |
| `schedule_dynamic` | tested only | it attaches dynamic OpenMP scheduling to an enclosing LIR loop nest |
| `set_memory` | tested only | it puts values in other cells |
| `simd` | certified | for all sizes |
| `skew` | certified | for all sizes |
| `specialize` | tested only | it starts from another kernel, and `certify` is about that one |
| `specialize_when` | tested only | it makes several programs and a check that chooses one |
| `split` | certified | not of a sum that is not written out |
| `split_complex` | tested only | it puts values in other cells, and computes them with other operations |
| `split_reduce` | tested only | it adds up the parts of a sum on their own |
| `split_roles` | tested only | it splits producer and consumer roles inside an enclosing LIR loop nest |
| `stage_gather` | tested only | it stages indirect loads inside an enclosing LIR loop nest |
| `substitute` | tested only | it computes with other operations |
| `swizzle_local` | not covered | it asks for a CUDA instruction that the Lean syntax does not have |
| `tabulate` | tested only | it computes with other operations; compared within a bound |
| `tag` | certified | for loop tags; not of a sum's own loop |
| `tile` | certified | for all sizes |
| `tile_image` | certified | for all sizes |
| `tile_sums` | tested only | it is an `expand_reduction` and steps on the loops, then a `contract` of the sums; the report certifies the steps before the `contract` |
| `tile_waterfall` | tested only | it gives a statement a loop for each part of its domain |
| `unroll` | certified | as a `split` and a tag |
| `use_tensor_core` | tested only | it asks for a processor instruction that the Lean syntax does not have |
| `vectorize` | certified | as `split` and `simd` |
| `warp_specialize` | not covered | it asks for a CUDA instruction that the Lean syntax does not have |
| `with_compiler_hint` | tested only | it attaches opt-in backend compiler pragmas, symbol naming, or flags outside Lean's exact syntax |
| `with_epilogue` | tested only | it computes with other operations (fused caller-supplied post-processing epilogue) |
| `with_ftz` | tested only | it sets opt-in fp_relaxed x86 MXCSR subnormal flushing outside Lean's exact arithmetic model |
| `with_host_isa` | certified | it changes how C is compiled, which is trusted |
| `with_prologue` | tested only | it computes with other operations (fused caller-supplied input prologue view) |

`certify()` is about one kernel. These make another pipeline, and none is certified:

| Step of a pipeline | | |
|---|---|---|
| `Pipeline.equilibrate_edges` | tested only | it changes tables and what a buffer holds; each kernel is compared with the old one, entry by entry |
| `Pipeline.fuse_stages` | tested only | it makes one kernel of two |
| `Pipeline.precision` | tested only | it computes with other types |
| `Pipeline.propagate_layouts` | tested only | it puts values in other cells; isl compares each access with the copy that is left out |
| `Pipeline.prune_dead_slices` | tested only | it leaves out what no output needs |

| Step of a derivation on a table | | |
|---|---|---|
| `stabilize(method="equilibrate")` | tested only | it scales a table by powers of two and is compared bit by bit; not exact with `radix2=False` |
| `approximate(method="sparsify")` | tested only | it leaves out terms that hold a cell of the table as a factor; without `mode="structural"` within a bound for each column of the table |

Three functions outside a schedule also take a kernel and return one:
`RowBlockLayout.remap_kernel` (with its two subclasses), `fuse_kernels` and
`Pipeline.prune_dead_slices`. They are tested only. isl checks that every statement
still runs once, and that no two that share a cell change places.

## What you have to agree with

A proof is about definitions. These are in
[`Program.lean`](../verified/Program.lean), which holds nothing else.

- **Memory** gives each cell a value. A cell is an array's name and a list of
  integers. Arrays with different names never overlap.
- **An instance** makes all its reads and then its one write. The array may convert
  the value it is given, as a `float32` array does. Of a choice `a if c else b`, both
  branches count as read, which can only make the checker stricter.
- **A loop** takes the values from its lower bound up to, not including, its upper
  bound. Integers have no largest value.
- **A guard** is a condition on sizes and loop variables.
- **A parallel loop** promises no order between its iterations. What comes after the
  loop waits for all of them.
- **The result** is every cell that is not in a scratch array.

## What is tested, not proved

[`loopty.ir.lean_program`](../src/loopty/ir/lean_program.py) writes a traced kernel
in Lean's syntax. Nothing proves that the Lean program means what the kernel means. A
test runs both: Lean runs the exported program on symbols, numpy puts in the numbers,
and Loopty's interpreter runs the kernel. Each instance must read the same cells, the
writes must come in the same order, and every bit of the result must agree. The kernels have triangular loops, scratch that is
overwritten, nested sums, `float32` updates, a choice between two values and integer
guards, at sizes 0, 1 and larger.

## The generated C, read back

The program that runs is not the scheduled kernel but C text printed from it.
[`read_back`](../src/loopty/verify/read_back.py) reads that text and compares it with
the schedule:

```python
from loopty.verify.read_back import read_back

result = read_back(matvec)     # a kernel, or a Schedule for the C target
result.verdict                 # "accepted", "refused" or "not read back"
result.reason                  # why, where it is not accepted
result.needs                   # integer arithmetic that has to fit, often none
```

The [reader](../src/loopty/verify/c_reader.py) shares no code with what printed the
text. It knows loops, guards, integer subscripts, reads, scalar arithmetic and the
functions of `math.h`. Everything else is refused with its line, for example OpenMP
pragmas, vector intrinsics, calls into BLAS, `while`, `else` and `+=`.

The comparison is in Python, with isl for the integers, and holds for every size. It
is not a Lean proof. It accepts when:

- the statements come in the order of the schedule, share the same loops, and run at
  the same points;
- each writes the same cell and applies the same operations to the same cells, in the
  same types. Every conversion C makes silently counts as an operation. `a + b` for
  `b + a`, `0.1f` for `0.1` and a missing `fp-contract=off` are all refused;
- no counter, bound or subscript that depends on a loop leaves its C type. With
  `int32_t i`, the subscript `n * i + j` is refused.

The C target declares sizes, strides and the lengths of rows in 64 bits. No array in
memory has 2^57 cells, so their sums fit, and an address may pass through any value on
the way because its sums and products wrap (`-fwrapv`). Two kinds of arithmetic fit for
some calls and not for others: a product of sizes in a loop bound or a guard, `n * n` in
64 bits, and a number the caller passes, such as `last: np.int32` in `last - 1`.
`result.needs` lists them, and an acceptance holds only where they fit.
C's `/` and `%` cut toward zero, and Loopty's `//` and `%` round down. The reader keeps
the two apart, and C that differs from the kernel at a negative number is refused.

`result.lean("matvec", {"m": 2, "n": 3})` writes the schedule and the C that was read as
two programs for the Lean checker above, at the sizes given.

OpenCL and CUDA text is not compared with the schedule. One thing about it is checked, by
[another reader](../src/loopty/verify/address_reader.py) of the types in C, OpenCL C and
CUDA C++:

| Of the generated text | C | OpenCL, CUDA |
|---|---|---|
| the same steps as the schedule | compared, for all sizes | not covered |
| no address leaves the type it is computed in | compared, for all sizes | tested only: `read_addresses(schedule)` lists each one that may |

`read_addresses` takes the largest value of each size from isl, as the printer does, so a
wrong bound there would pass both.

`scripts/read_back.py` runs the comparison over every kernel of the standard library, the
examples and the test kernels, and CI fails when one is refused or plain C is not read.

You still trust:

- **the reader**, and the comparison with isl. They are tested on planted changes and
  not proved;
- **the C compiler and its flags**, on a machine where `int` has 32 bits and `long` 64
  and where a `float` operation is rounded to `float`;
- **loopy's steps before the text**: its preprocessing and its scheduler give the
  schedule that the C is compared with;
- **the call**: that the arrays passed do not overlap, and that the row offsets fit
  `int32`, which the call checks.

How C rounds `x ** n` is not compared: loopy prints a call of `pow` or a loop of products.

## What is outside

- **Subscripts, bounds and guards that read data**, such as `x[col[i]]` or a loop as
  long as `cnt[i]`. The syntax has no place for them, and the exporter refuses them by
  name. It also refuses `argmin` and `argmax`, arrays over a union of domains, and
  programs that check their data as they run.
- **Regrouped sums in the checker for fixed sizes.** `check` refuses the terms of a sum
  in another order, also for integers. A [certificate](#a-schedule-for-every-size) allows
  it, as a claim about exact arithmetic.
- **Renamed storage in the fixed-size checker.** `check` refuses renamed or contracted
  storage at one size; all-size certificates cover `contract` and `rename` through
  [`Remap.lean`](../verified/Remap.lean).
- **Accesses in bounds, and integer overflow.** Lean's memory has no end and its
  integers no limit. Other checks cover these.
- **Threads inside an instance.** In Lean one instance runs as a whole. Real threads
  mix the reads and writes of two instances. In an accepted program two instances
  without an order never write a cell the other touches, so there is nothing for them
  to race on. For a certificate `Certificate.one_at_a_time` proves the absence of such
  pairs. That real threads then give the result of one order is an argument, not a proof.
- **Barriers, messages and caches of a device.** A parallel loop that something else
  waits for needs a barrier in the generated code, and nothing here looks for it.
- **The generated OpenCL, CUDA and WebAssembly, the compilers and the hardware.** For
  plain C, see above.
- **Whether the kernel is the formula you meant.**
