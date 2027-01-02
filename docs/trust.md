# What you can rely on

Loopty checks some things, trusts others, and says nothing about the rest. This page lists
all three, and the holes we know of.

Loopty is early research software. If a sentence here is not true of the code, that is a
bug. Please [report it](https://github.com/xywei/loopty/issues).

## Five words

Every check leaves a row in a table, the ledger. `loopty run FILE` prints it, and so does
`loopty check --table FILE`. The word in front of a row says how much it is worth.

| Word | What it means |
| --- | --- |
| `proved` | Lean's kernel accepted a proof. |
| `decided` | A program answered yes, and no proof is kept. It is isl for the integer questions of a kernel. |
| `tested` | It held for the inputs that were tried. |
| `assumed` | Nobody checked it. |
| `refuted` | It is false, and the row has an example. |

`decided (heuristic)` is weaker than `decided`. It comes from a computer algebra system,
which can be wrong.

You need [Lean](lean-checks.md) for `proved`. Without it the same rows say `decided`.

## What is checked

| Claim | How | For which sizes |
| --- | --- | --- |
| Each read and write is inside its array | isl, and Lean if you have it | all |
| The same, where an index comes from data, as in `x[col[i]]` | the values are checked when you call the compiled kernel | this call; [see the hole below](#known-holes) |
| A step such as `tile` runs each iteration once | isl, and Lean if you have it | all |
| A step keeps a write before the reads that need it | isl, and Lean if you have it | all |
| The kernel Loopty traced does what your Python does | both are run and compared | your example inputs and a few small random ones |
| The compiled kernel gives the same numbers as your Python | `loopty run` runs both and compares them, within a tolerance for the kind of arithmetic | your example inputs |
| The schedule leaves the same memory as the kernel | `schedule.certify()` asks Lean, for [some of the steps](lean-meaning.md#a-schedule-for-every-size) | all |
| The printed C does what the schedule says | `read_back(schedule)` reads the C and compares it, for [plain C only](lean-meaning.md#the-generated-c-read-back) | all |

The last two run only when you ask. `compile_c()` does not wait for them.

**If a check fails, you get an error.** A step that breaks an order is refused where you
write it, with two iterations that show why. `compile_c()` refuses a kernel that reads
outside an array.

**If a question is too hard, you get a warning.** isl answers questions about sums and
fixed multiples of loop variables. `x[i*i]` is not one of them. The kernel is then built on
an open fact, and the warning names it. Set `LOOPTY_STRICT=1` to get an error instead. An
open question about an index is also checked when you call the kernel.

**Each call of a kernel from `compile_c()` checks its arguments.** The shapes have to fit. Two arrays may not overlap if
the kernel writes one of them. An array that is written may not be read-only.
`compile_c(check_contract=False)` turns off the checks of overlaps and of index values. Then
these are your responsibility. Some other ways to run a kernel
[check less](#known-holes).

## What is trusted

A mistake in one of these can make a wrong answer look right.

- **Loopty's reading of your kernel.** isl and Lean are asked about the reads, writes and
  order that Loopty found. If it missed a read, both miss it. The comparison with your
  Python is what guards against this, and it is a test.
- **isl**, for every row that says `decided`. Loopty answers some easy questions with its
  own code before it asks isl, and that code is trusted in the same way.
- **Lean's kernel**, for every row that says `proved`, and the code in Lanky and Loopty that
  prints a claim as Lean. A wrong printer proves the wrong statement.
  `loopty check --show-lean` prints the Lean, so you can read it.
- **The printers of code.** By default [Loopy](https://github.com/inducer/loopy) turns a
  schedule into loops and prints them. With `backend="lir"` Loopty does it.
- **Hand-written templates.** Some fast kernels for AVX-512, WebAssembly and CUDA are not
  printed from your schedule. Loopty puts in C or CUDA that a person wrote. Before that it
  compares the loops, the mask and the arithmetic of your kernel with the pattern the template
  is for. That comparison is trusted, and nothing checks that the text of a template computes
  its pattern.
- **The reader of generated C.** It is tested on C with planted mistakes, and not proved.
- **The compilers, and the flags they are given.** Loopty tries a compiler on
  [the faults it knows](compiler-faults.md) and avoids them. It cannot know the others.
- **The processor, the memory and the device driver.**
- **NumPy, Python and the operating system.**
- **Your word.** `waive(name, reason=...)` accepts an open fact, and `invalidate_checked` is
  yours to call. Loopty cannot check either.
- **Whoever can write to your cache directory.** They can put in an answer that nobody gave.
  So Loopty does not use its cache in a directory that other users can write to. Lanky, which
  keeps Lean's answers, does not look at this.

## What is not claimed

- **Time.** Nothing proves how long a kernel takes, or that one schedule is faster than
  another. A [roofline](roofline.md) is an estimate.
- **Memory use.** Nothing proves how much memory a build or a call takes.
- **That a kernel is the right formula.** Loopty compares a schedule with your kernel. Whether
  the kernel computes what you meant is a question for your tests, or for a
  [proof](right-values.md) of a small one.
- **The last bits.** Some steps change how a sum is rounded. The ledger says within which
  tolerance two runs agreed. A kernel can state its own, and what is right at a tie:
  [Say how close is close enough](tolerance.md).
- **OpenCL and CUDA text.** It is not compared with the schedule.
  [CUDA](cuda.md#what-is-not-checked-yet) lists more that is not checked.
- **Device drivers**, and what a kernel does on a device that nobody ran it on.
- **Secrets.** Run time, memory traffic and power may depend on your data. Do not use Loopty
  for cryptography.
- **Other programs.** If another thread writes to an array during a call, nothing here holds.

## Kept answers

Loopty keeps answers on disk, so that the next run is quick. An answer is kept under
everything it depends on. Change one of those and the question is asked again.

| Kept | Asked again when this changes |
| --- | --- |
| isl's answers | the question, the version of islpy, Loopty's code that asks it |
| the start of a schedule | the kernel, the target, the layouts, the version or the code of Loopty, Lanky, Loopy and isl |
| compiled C | the C, the flags, the compiler, the processor |
| a kernel built by [`Kernel.compile_c`](host.md#check-once-start-fast-in-every-later-process) | all of the above, and what the kernel and its schedule read |
| the compiled Lean files | their text, and the exact build of Lean |
| Lean's answers, kept by [Lanky](https://github.com/xywei/lanky/blob/main/docs/trust-boundary.md) | the whole statement and its proof, the version of Lean and of Mathlib |

`LOOPTY_CACHE_DIR=off` and `LOOPTY_BUILD_CACHE=off` keep nothing of Loopty's.
`LANKY_LEAN_PROOF_CACHE=off` does the same for Lean's answers. Loopy keeps a cache of its own
for the code it prints, and it is trusted with Loopy.

If you save a file while `loopty run` works on it, you get no answer. It tells you to run it
again.

## Known holes

- **An index array changed in place is not checked again.** `compile_c()` checks the values of
  an index array once. If you then write a bad index into the same array, the next call reads
  or writes outside. Until [this is fixed](https://github.com/xywei/loopty/issues/1117), pass
  `checking_once=False`, or call `invalidate_checked` after a change, as below.
- **Some other ways to run a kernel check less.** The `.mjs` module beside a `.wasm` file
  checks nothing. A call from C checks nothing unless it calls the
  [entry check](aot.md) first. A compiled pipeline does not check ragged rows, or an index
  array that one of its stages writes.
  [`assumptions_of(...)`](verification-and-numerics.md#what-a-call-has-to-keep) lists what
  each way to call checks.
- **A quick edit can be missed.** Python keeps a compiled copy of each file. It takes the old
  copy if you save twice within a second and the length stays the same. `loopty run` and
  `loopty check` then answer for the old text. Lanky 0.19 has this hole, and
  [the fix](https://github.com/xywei/lanky/pull/346) comes with the next one. Until then, set
  `PYTHONDONTWRITEBYTECODE=1` and delete the `__pycache__` folders you have.
- **An imported file can change during a run.** With Lanky 0.19, `loopty run` looks again at the
  file you named, and not at the files it imports. The same Lanky issue covers this.

The first hole in code, and two ways around it:

```python
import numpy as np
from loopty import Arr, Fin, Real, dims, invalidate_checked, kernel

n, m = dims("n m")

@kernel
def gather(col: Arr[n, Fin[m]], x: Arr[m, Real], y: Arr[n, Real]):
    for i in Fin[n]:
        y[i] = x[col[i]]

col = np.array([0, 1, 2])

careful = gather.compile_c(checking_once=False)   # check at every call

fast = gather.compile_c()                         # or check once
fast(col=col, x=np.ones(4), y=np.zeros(3))
col[0] = 3
invalidate_checked(col)                           # and say when it changed
```

## More detail

- [Soundness, precision and numerics](verification-and-numerics.md): the checks of a call and
  of a build.
- [isl decides, Lean checks](lean-checks.md): how a fact becomes a theorem.
- [What the Lean checker checks](lean-meaning.md): which steps `certify()` covers.
- [Reuse proof decisions](reuse.md): answers reused in one program.
