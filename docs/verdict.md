# The verdict of a build

A verdict says what a compiled kernel takes for granted. It lists the conditions
the kernel needs and who checks them, what nobody proved, which libraries and tools
are trusted, and what was decided by which oracle.

`loopty check FILE --table` prints the facts of a source file. A verdict is about
one build, and it stays beside the files of that build.

```python
import numpy as np
from loopty import Arr, Fin, Real, Schedule, dims, kernel
from loopty.backends.verdict import verdict_of

n, m = dims("n m")

@kernel
def gather(idx: Arr[Fin[n], Fin[m]], x: Arr[Fin[m], Real], y: Arr[Fin[n], Real]):
    for i in y.dom:
        y[i] = x[idx[i]]

fast = Schedule(gather, target="c").assume(gather.m >= 4).compile_c()
print(verdict_of(fast))
```

The text begins with what the result rests on:

```text
gather
  after assume(gather.m >= 4)
  Takes as given
    the arrays have their declared shapes and element types
        checked at every call
    m >= 4, which the schedule assumes
        checked at every call
    no array that is written overlaps another
        checked at every call
    the values of idx are in bounds
        checked at the first call with each array
  Not proved
    nothing
  Trusted as it is
    nothing
  Decided or proved
    4 decided by isl
    1 decided by type
```

All facts of a kernel hold under all of its conditions. A fact that isl decides may
use any of them, and isl does not say which.

## Where it comes from

Builds that write files write `NAME.verdict.json` beside them. Pass `verdict=False`
to leave it out.

| Build | File | Who checks a call |
| --- | --- | --- |
| `build_library(..., target="c")` | in the output folder | `AOTLibrary` checks. A call from C is not checked. Nobody checks that arrays do not overlap. |
| `build_library(..., target="wasm")` | in the output folder | nobody |
| `build_binary(...)` | beside the program | nobody |
| `compile_wasm(...).save(folder)` | beside the `.wasm` | `WasmModule.run` checks shapes and `require(...)`. It does not check `.assume(...)` or the values of an index array. |
| `pipeline.compile_wasm(...).save(folder)` | beside the `.wasm` | `run` checks the shapes only |
| `pipeline.emit_cuda_driver(...).save(folder)` | beside the `.cu` | the driver stops where the sizes are others than those assumed |

Builds for this process write no file. Ask `verdict_of(built)` after `compile()`,
`compile_c()`, `compiled()`, or a pipeline's compile method, and call
`.save(folder)` to keep it. A schedule or a kernel has a verdict too, with nobody to
check its calls.

`verdict_of` does not build or run anything. It may ask isl for facts that the build
did not need. `build_library` and its like ask for these facts as they write the
file.

A build does not fail because its verdict could not be made. It gives the warning
`VerdictNotWritten` and removes the verdict of the build before.

## What is in the file

Each kernel has these lists:

- `assumes`: each condition in words (`text`), as it was written (`condition`), as
  isl reads it (`isl`, for sizes), and who checks it (`checked_by`).
- `not_proved`: each fact that no oracle decided, with the reason. `accepted` is the
  reason given to `waive(...)`.
- `facts`: every fact with its evidence. From weak to strong: `refuted`,
  `undecided`, `tested`, `runtime-checked`, `decided (heuristic)`, `decided`,
  `proved`, `certified`.
- `templates`: hand-written code that replaced the generated loops.
- `calls`: functions of other libraries, which are trusted to compute what their
  name says. C that was given to the build, such as the `main` of a program, has its
  SHA-256.
- `kernel_sha256` and `schedule_sha256`. They are `null` where a part of the kernel
  has no content that can be named in every process.

The whole build has its `tools` with versions and flags, and the `lean_axioms` that
its proofs rest on. Lean is listed only where it checked something.

`digest` is the SHA-256 of all of this. The same source, tools and flags give the
same digest in any folder and at any time. A line added above a kernel does not
change it. Two parts are left out of the digest: `places` says where each fact is in
the source, and `outputs` has the SHA-256 of the files that were written.

The digest finds a file that was changed by accident. It is not a signature, and
anyone can compute a new one.

## Print it and compare it

`loopty verdict` takes a file, its name without the suffix, or a folder:

```sh
loopty verdict build/gather
loopty verdict build --against verdicts
```

The command refuses a verdict whose files beside it are from another build.

With `--against` it compares with an earlier verdict, such as one you committed. It
exits with 1 where the new one is weaker, and with 2 where a file cannot be read. A
verdict is weaker where

- it assumes one more condition, or a condition is checked less often;
- one more fact is not proved, or was waived;
- a fact is gone, says something else, rests on more, or has weaker evidence;
- it uses one more template, library function, tool or Lean axiom, or the C that was
  given is another;
- the compiler is given a flag that may change results, such as `-ffast-math`, or
  lost one that loopty needs, such as `-fwrapv`.

Everything else passes. Another compiler, another version and flags such as
`-march=native` are only told. `--same-tools` makes them fail too.

A new verdict that proves more passes, and so does one that assumes less. The
comparison does not ask whether the kernel still computes the same. A change from
`2 * x[i]` to `3 * x[i]` rests on the same facts, so it passes with the note `the
kernel is another one`. Where a change gives the accesses other names, the old facts
are gone and the comparison fails. Read the difference, and commit the new file.

For continuous integration, build and then run the command. In a test, use the same
comparison from Python:

```python
from loopty.backends.verdict import require_no_weaker

plain = Schedule(gather, target="c")
before, now = verdict_of(plain.assume(gather.m >= 4)), verdict_of(plain)
require_no_weaker(before, now)  # raises VerdictWeaker where now is weaker
```

`read(path)` gives the verdict in a file.

## What it does not say

- A verdict is loopty's own account. Nobody checks it independently. Loopty, isl, the
  compiler and the C library are trusted, which is why they are listed.
- Facts are about indices, order and the steps of the schedule. How close a
  floating-point result is to the exact one is not among them, unless the kernel
  [states a tolerance](tolerance.md) or a step states a fact about it. The ranges that
  a tolerance is stated for are in `assumes`, and nobody checks them.
- For a pipeline, loopty plans the memory that the stages share, and no oracle
  decides that plan. It is listed as not proved.
- There is no verdict yet for `StageBundle` and `DispatchBundle`, MPI, adaptive
  work-group sizes, kernels that are generic in a type, or wheels.

See also [Soundness, precision & numerics](verification-and-numerics.md) and
[AOT libraries & peer backends](aot.md).
