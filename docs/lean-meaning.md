# What the Lean checker checks

A schedule changes the order of a kernel's work. The result must not change.
The files in [`verified/`](../verified/README.md) state this in Lean and prove it:
if the checker accepts a reordering, both kernels leave the same numbers in
memory.

This page says what that sentence covers, which definitions you have to agree
with, and what is outside. [isl decides, Lean checks](lean-checks.md) is about the
separate facts in a kernel's ledger.

No schedule step calls this checker yet. It checks the kernels written out in
`verified/`, each at a size that is named there.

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
and every number of steps. That proof is written by hand.

Lean's kernel evaluates `check` itself. No compiled code is trusted, no proof is left
open, and CI tests that the theorems rest only on Lean's three standard axioms.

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

`RowBlockLayout.remap_kernel` (with its two subclasses), `fuse_kernels` and
`Pipeline.prune_dead_slices` take a kernel and return one. They are tested too: isl
checks that every statement still runs once, and that no two that share a cell change
places.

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
- **Regrouped sums.** Adding the terms of a sum in another order is refused, also for
  integers.
- **Renamed storage.** If the target gives each row a scratch array of its own, it
  writes other cells, and the checker refuses it.
- **Accesses in bounds, and integer overflow.** Lean's memory has no end and its
  integers no limit. Other checks cover these.
- **Threads inside an instance.** In Lean one instance runs as a whole. Real threads
  mix the reads and writes of two instances. In an accepted program two instances
  without an order never write a cell the other touches, so there is nothing for them
  to race on. This last step is an argument, not a proof.
- **Barriers, messages and caches of a device.** A parallel loop that something else
  waits for needs a barrier in the generated code, and nothing here looks for it.
- **The generated OpenCL, CUDA and WebAssembly, the compilers and the hardware.** For
  plain C, see above.
- **Whether the kernel is the formula you meant.**
