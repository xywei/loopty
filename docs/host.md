# Understand a CPU build

A CPU can perform the same operation on several values in one instruction.
These parallel positions are **vector lanes**. A compiler chooses whether
to use them, even after you establish that iterations can run independently.

For explicit loads, arithmetic and stores on contiguous arrays, try the
[host vector adapter](host-vectors.md).

## Ask the compiler about a batch

Think of each column as one ray. At each sample along the rays, scale
all the columns. The last index varies fastest in a C-contiguous array.
This puts adjacent rays next to each other in memory.

Save the blocks in order and run the file in a [development environment](setup.md)
with GCC or Clang.

```python
from __future__ import annotations
import numpy as np
from lanky.prelude import Real
from loopty import Arr, Fin, Schedule, kernel
from loopty.verify.artifact import vectorization_report

@kernel
def scale(x: Arr[Fin[n], Fin[r], Real],
          weight: Arr[Fin[n], Real],
          y: Arr[Fin[n], Fin[r], Real]):
    for i, j in y.dom:
        y[i, j] = weight[i] * x[i, j] + 1.0

s = Schedule(scale).simd(scale.j).with_host_isa(contract=False)
args = dict(x=np.ones((8, 128)), weight=np.arange(8.0), y=np.empty((8, 128)))
report = vectorization_report(s, args)
for line, text in enumerate(report.source.splitlines(), 1):
    print(line, text)
print(report)
```

Match the line numbers in `kernel.c` to the numbered source. Check which
loop a remark refers to. A compiler can reject the outer loop and still use
vectors on the inner loop. A message about a complicated access pattern is
a reason to inspect strides, indirect indices and branches. Try interchanging
two independent loops and compare the reports.

The report makes a checked call on private copies and rebuilds the same
source with diagnostic flags. Inspect `report.compiler` and `report.flags`.
Remarks describe the compiler's attempts. Check assembly and timings
separately. A silent compiler leaves the question open.

## Flags every C build has

Every C build of loopty, WebAssembly included, has `-fwrapv`, so signed
integers wrap round as numpy's do, and `-fno-math-errno`, so a math call such
as `sinh` or `sqrt` sets no `errno`. The second lets the compiler make a call
whose inputs do not change in a loop once before the loop, and make `sqrt` a
vector instruction. Neither changes a value. Both are in
`loopty.backends.toolchain.C_FLAGS`, part of the build command and of the
build cache's key. `with_host_isa()` adds `-march=native`,
`-fno-trapping-math` and the contraction choice below.

## Known faults of compilers and drivers

```console
$ loopty doctor
gcc 16.2.0, /usr/bin/gcc        good, with a workaround that loopty uses (loop splitting, #777)
zig 0.17.1 for WebAssembly      good
PoCL 7.2, CPU                   good, with a workaround that loopty uses (stores that run twice, #764)
```

`loopty doctor` says whether the compilers and OpenCL devices on your machine give
right numbers. It exits with 1 if one is wrong and loopty cannot avoid it, and says
what to use instead. `--json` prints the numbers of every check. You never have to
run it, because loopty makes the same checks by itself.

A compiler can give wrong numbers for right C. loopty tries a compiler before the
first build with it: it compiles and runs a small program for each known fault,
and compares whole numbers. A compiler with a fault gets the flag that avoids it.
You see nothing and set nothing.

| Fault | Seen in | Flag |
| --- | --- | --- |
| [#777](https://github.com/xywei/loopty/issues/777): a loop whose first two rounds are special | GCC 14, 15, 16 | `-fno-split-loops` |
| [#821](https://github.com/xywei/loopty/pull/821): `acc + x * w` in relaxed WebAssembly with fast math | clang 21, also inside `ziglang` 0.16.0 | `-ffp-contract=off` |
| [#764](https://github.com/xywei/loopty/issues/764): a store under a condition runs twice, or the program crashes or never ends | PoCL 7.0, 7.2 on a CPU | `-cl-opt-disable`, only for kernels with a condition or a work-group of open size |
| [#764](https://github.com/xywei/loopty/issues/764): an update like `y[i] = y[i] + 1` runs twice in a loop that also has a condition with another loop in it | PoCL 7.0 on a CPU | none: loopty refuses such a kernel there |

This takes less than a second for a compiler and a few seconds for PoCL, once. The
answer is kept on disk, and a compiler that was updated is tried again. `loopty
cache clear --tier compiler_checks` forgets the answers.

You get a message in two cases:

- **The check did not finish**, or this machine cannot run what the compiler makes.
  loopty then uses the flag, if there is one, and says so.
- **No flag avoids the fault.** loopty refuses to build with that compiler and says
  what to do, with the name of a compiler on your machine that is right, if there
  is one.

A pass means that the compiler does not have the faults in the table. It can have
others. The table is `KNOWN_FAULTS` in `loopty.backends.known_faults`.

### Check one kernel on everything you have

```python
from __future__ import annotations
from loopty import Arr, Fin, Real, Schedule, dims, kernel, reduce_sum

n, = dims("n")

@kernel
def dot(x: Arr[Fin[n], Real], w: Arr[Fin[n], Real], y: Arr[Fin[1], Real]):
    y[0] = reduce_sum(x[i] * w[i] for i in x.dom)

sched = Schedule(dot, target="c")
print(sched.cross_check())
```

On a machine with a faulty compiler it prints, for example:

```text
dot, at n = 0, 1, 2, 3, 4 and 17:
  plain Python                 right
  the interpreter              right
  gcc 16.2.0                   right
  zig 0.16.0 for WebAssembly   wrong: y[0] = -5, and it has to be 4
  PoCL 7.2, CPU                right
Nothing rounds on these numbers, so all results have to be equal to the last digit.

zig 0.16.0 for WebAssembly computes dot wrongly at -O3 -ffast-math -mrelaxed-simd. Loopty's C is right: the same C gives y[0] = 4 at -O0 and -5 at -O3.
What to do: compile_wasm(sched, relaxed_simd=False) avoids it. So does the flag -ffp-contract=off.
Example without loopty: ./fault_zig_0.16.0_dot.c
Please report it, so that loopty avoids it for everyone: https://github.com/xywei/loopty/issues/new (add the file)
```

`cross_check()` chooses small inputs from the types of the kernel and runs it in plain
Python, in the interpreter, and with every C compiler, WebAssembly compiler and OpenCL
device it finds. A tool that is missing, or that cannot run this kernel, is listed as
not checked. The answer is true if nothing is wrong, so `assert sched.cross_check()`
is a test. To check on your own inputs, pass them: `sched.cross_check(x=x, w=w, y=y)`.

If a result is wrong, loopty finds out who is at fault. It makes the program smaller and
tries other levels and flags. If the C is also wrong at `-O0`, or a sanitizer finds an
error in it, the message says that the fault is loopty's.

With `LOOPTY_CROSS_CHECK=1` in the environment, every compiled kernel is checked this way
before its first run. If the compiler or device you use is wrong, the call stops with the
message above. If only another one is wrong, you get a warning. `0`, `false` and `off`
switch it off.

`loopty doctor --minutes 5` tries random kernels on your compilers and devices for five
minutes.

Agreement is evidence, not a proof:

- Only small inputs are tried. A fault that needs large arrays stays hidden.
- Tools built on the same compiler library can share a fault. The report names them.
- CUDA is not run, nor complex numbers on WebAssembly.

## Keep rounding separate from instruction selection

With `contract=False` the multiply rounds before the add. With
`contract=True` a compiler can use one fused instruction and round once.
The answers can differ when large values nearly cancel. The default
`with_host_isa()` follows the output types for compatibility. Exact outputs
prohibit contraction. Disabling contraction alone cannot guarantee identical
results across math libraries or reduction orders.

## See how many digits rounding costs

`check_rounding` runs the compiled kernel, then the same formulas in 40-digit arithmetic, and reports the entry where the two are furthest apart. It needs mpmath: `pip install 'loopty[precision]'`.

```python
from __future__ import annotations
import numpy as np
from loopty import Arr, Fin, Real, dims, kernel
from loopty.perf.tools import check_rounding

n, = dims("n")

@kernel
def shifted(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    for i in x.dom:
        y[i] = (x[i] + 1.0) - 1.0

report = check_rounding(shifted, dict(x=np.array([0.5, 1e-9]), y=np.zeros(2)))
print(report)                  # shifted: 8.3e-08 relative, in y[1]
print(float(report.worst))
print(report.errors["y"])      # the relative error of every entry
```

Pass a schedule to check the code it compiles to. The input arrays are taken as exact, and a number in the source such as `0.1` is read as it is written. Python computes a constant such as `1 / 3` before Loopty sees it, so it is read as the 16-digit number Python made. The report covers rounding only: a series cut off too early gives the same answer in both runs.

High precision runs in Python, so choose small sizes. Three thousand statement instances took about a second on an older server. The kernel itself still refuses extended-precision arrays.

## Check once, start fast in every later process

Tracing a kernel and proving its schedule can take seconds, which a script
that computes one small table pays each time it runs. `Kernel.compile_c`
keeps the result on disk. Give it the schedule as a function:

```python
fast = scale.compile_c(lambda s: s.simd(scale.j))
fast(**args)
print(fast.startup)
```

The first process checks and compiles. A later process that asks for the same
kernel and the same schedule loads the compiled kernel, and neither traces nor
checks again. `fast.startup` says which of the two happened, and why. Warnings of
the check are shown by the process that checks.

The kernel is checked again whenever something it was made from changes:

- its source, or a function it calls, in this module or another;
- a constant, an array or a type it reads, by value;
- the function that makes the schedule, with the lambdas inside it;
- the build options, a `LOOPTY_*` setting, the compiler or the processor;
- the version of loopty, of islpy, or of another package the check runs.

Some things cannot be read for their content: a module passed around as a
whole, an instance of your own class, a value from the environment or from a
file. A kernel or a schedule that uses one is checked in every process, and
`fast.startup` names it. Usually the fix is to put the number the kernel needs
in a plain variable. A damaged file in the cache counts as no file.

`loopty cache stats` shows what is kept and `loopty cache clear` removes it.
The files are in `$XDG_CACHE_HOME/loopty`, or where `LOOPTY_CACHE_DIR` says.

## Bind the buffers once

For many small calls, Python argument processing can cost more than the
arithmetic. `prepare` checks the arguments **and runs the first call**.
Then refill data in place and reuse the zero-argument callable.

```python
run = s.compiled()
step = run.prepare(**args)
for value in (2., 3., 4.):
    args["x"].fill(value)
    step()
    np.testing.assert_array_equal(
        args["y"], args["weight"][:, None] * args["x"] + 1
    )
```

Keep the same arrays, shapes, strides and dtypes. Index arrays, counts
and offsets used for validation must keep their values. Rebinding the
dictionary to another array leaves the prepared call using the old buffer.
Prepare again when bindings change. Use an ordinary checked call when safety
depends on changing data. See [device calls](device-runs.md) for GPU arrays.

A `compile_c` kernel has the same in `bind`, which does not run the kernel:
`step = fast.bind(x=x, y=y)`. It keeps the addresses of the arrays, so each has to
be of the type the kernel reads and contiguous. An array that a plain call would
convert, such as an `int64` one for a `float64` argument, is refused by name.

## Measure one cost at a time

The [host suite](../benchmarks/README.md#host-workloads-and-call-overhead)
compares two paths through the same compiled kernel. Use `args19` and
`args50` to vary argument count while keeping the vector length fixed.
The work inside the kernel also grows with the number of inputs. Compare
the two call paths **within each case** to isolate the effect of binding.
For a long sequence of unrolled statements, use `cold_schedule` to separate
schedule construction from compilation and first execution.

| Question | Evidence |
| --- | --- |
| Did the schedule preserve dependencies? | [Schedule inspector](inspect.md) |
| Did a compiler try to vectorize this loop? | Compiler remarks for this build |
| Did the measured result match the reference? | Maximum absolute error and tolerances |
| Is one call path faster here? | Warm samples, repeated with another seed |
| Will a GPU block fit? | [Resource limits and device attributes](resources.md) |

## The cost of checking a pointer

Each prepared call checks that its arrays still have the expected shape,
strides, dtype, write permission and address. A buffer can move even if it
later returns to the same shape. For writable C-contiguous arrays the guard
can briefly borrow a single byte through the buffer protocol to read the
address. Other arrays keep the NumPy address lookup.

| Arguments including output | NumPy lookup (A) | Buffer lookup (B) |
| ---: | ---: | ---: |
| 19 | 41.87 µs | 23.89 µs |
| 50 | 107.12 µs | 60.58 µs |

These are full warm prepared calls on one CPU. Each input contains 64
doubles. Both versions produced identical C source per case and matched
NumPy exactly. The check still scales with argument count.

Repeat on [the baseline](https://github.com/xywei/loopty/tree/6c2c184)
and this change with Python 3.13, NumPy 2.5.5 and Loopy 2025.2.

```bash
python -m benchmarks.host_suite --native --n 64 --seed 91 \
    --cases args19 args50 --rounds 13 --batch-size 30
```

Run in order ABBA for seed 91 and BAAB for seed 92. Each cell is the
median of the four [process medians](device-runs/prepared.csv) for one
guard. The measurements exclude compilation and preparation.

## Local arrays and stack-size protection

Prefer `work = local(Fin[m], Fin[n + D + 2], Real)` for kernel-local arrays.
Top-level `local(...)`, `Arr.zeros(...)`, and body-level `name: Arr[...]`
arrays are promoted off the C stack into reusable host scratch buffers.
Loop-scoped `local(...)` and `scratch(...)` arrays that exceed
`LOOPTY_MAX_STACK_BYTES` (default 256 KiB)—individually or cumulatively—are
automatically promoted to heap storage on sequential loops, or emit
`StackLimitWarning` when thread-private to an OpenMP-parallel loop.

For zero-error `ruff`, `basedpyright`, and `mypy` checking of kernel files,
combine `local(...)` with `typing.Annotated[Arr, Fin[n], Fin[2], Real]` and
`dims(...)` (see `docs/typing.md`).
