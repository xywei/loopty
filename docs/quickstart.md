# Quickstart

New to numerical kernels? Start with [your first computation](first.md).
Coming from CUDA, OpenCL, or Loopy? Start with the [GPU experts guide](for-gpu-experts.md)
for generated OpenCL C, `__local` tiling, coalescing/occupancy checks, and a side-by-side cheat sheet.
Looking for a one-page playbook (`Fin.loop`, `StageBundle`, `DispatchBundle`,
`PrecisionBudget`, `lint_numerics`, `loopty.aot.wheel`)? Jump straight to the
[Cheat sheet](cheatsheet.md) or [Canonical Loopty Recipes](idioms.md).
Looking for ready-made verified solvers (Krylov, FFT, Cholesky, ODE, CSR)?
See [Verified numerical methods](methods.md).
This guide uses a checkout so you can run the same commands as the
examples and inspect their output. The [glossary](glossary.md) explains the
notation as you go.

For a project of your own, install Loopty with `pip install loopty`. See
[Install](../README.md#install) for dependencies and compiler requirements.
To follow this guide, clone the repository.

```sh
git clone https://github.com/xywei/loopty.git
cd loopty
uv sync --group dev
```

`uv sync` installs Lanky from PyPI. If you installed Loopty with pip and use a
checkout of its release, follow the README's [Run it](../README.md#run-it)
instructions and omit `uv run` below.

The [output checker](../scripts/refresh_example_outputs.py) runs in CI
and checks each single-command console block against actual output.
An ellipsis (`...`) marks an excerpt.

## The sparse product

The [sparse matrix product](../examples/spmv.py) stores only selected entries
of a matrix. Each output row adds up a series of products. For entry `j` in
row `r`, `val[r, j]` gives the number to multiply and `col[r, j]` tells
you which element of `x` to use. Start with the last line of the kernel.

```python
@kernel
def spmv(
    cnt: Arr[Fin[n], Nat],
    col: Arr[Fin[n], Fin[cnt], Fin[m]],
    val: Arr[Fin[n], Fin[cnt], Real],
    x: Arr[Fin[m], Real],
    y: Arr[Fin[n], Real],
):
    for r in y.dom:
        y[r] = reduce_sum(val[r, j] * x[col[r, j]] for j in val.dom[r])
```

The output `y` is an argument because the kernel writes into it.
`y.dom` supplies its row indices. The number of stored entries can vary by
row, so `val.dom[r]` gives just the indices for row `r`. This is the
[fiber](glossary.md#arrays-and-indices) over that row. Its length is `cnt[r]`.
Each column index has type `Fin[m]`, the index type of `x`.

> **Shorthand for new kernels:** You can omit the explicit `cnt` parameter
> using count-free `Ragged("csr")` (`col: Arr[n, Ragged("csr"), Fin[m]]`,
> `val: Arr[n, Ragged("csr"), Real]`) and declare dimensions once with
> `n, m = dims("n m")`. To parallelize the ragged reduction itself on OpenCL
> without hitting Loopy's data-dependent-axis limit, use
> `Schedule(spmv, target="opencl").on_groups(spmv.r).parallel_reduce(spmv.j,
> device="auto")`. See [Canonical Loopty Recipes](idioms.md) and
> [Local arrays & static typing](typing.md).

`reduce_sum` combines the products into one value per row. The separate
`scan` kernel in the same file keeps every running total. Each step depends
on the previous one. See [reduction and scan](glossary.md#numerical-work).

Inside a traced loop, use a reduction or an indexed cell for an accumulator.
Loopty raises `TraceError` if you keep that state in a Python variable,
a global or a mutable container such as a list.

### Run it natively

```console
$ uv run python examples/spmv.py
counts  = [3 2 2 1 1 0]
offsets = [0 3 5 7 8 9 9]
y       = [ 0.4821 -0.8792 -0.0973 -0.5674  0.4291  0.    ]
dense   = [ 0.4821 -0.8792 -0.0973 -0.5674  0.4291  0.    ]

scan_monotone: n : Nat, cnt : Fn[Fin(n), Nat], off : Fn[Fin(n + 1), Nat] | off(0) == 0, forall r in Fin(n). off(r + 1) == off(r) + cnt(r) |- forall a in Fin(n + 1), b in Fin(n + 1) where a <= b. off(a) <= off(b)
  ok after 50 valid draws of 50

schedule: Schedule(spmv, target='c').split(spmv.j, 2).realize(spmv.y, tree=True)
  decided  isl  split(spmv.j, 2) renames the instances of spmv one for one
  decided  isl  the order after split(spmv.j, 2) runs every dependence of spmv forward
  decided  isl  the accumulation into spmv.y is reassociated by realize(spmv.y, tree=True), so its result is compared at 'reassoc'
device schedule: Schedule(spmv, target='c').on_groups(spmv.r).split(spmv.j, 32).on_items(spmv.j.inner).realize(spmv.y, tree=True)
  decided  isl  on_groups(spmv.r) renames the instances of spmv one for one
  decided  isl  the order after on_groups(spmv.r) runs every dependence of spmv forward, within one work item
  decided  isl  split(spmv.j, 32) renames the instances of spmv one for one
  decided  isl  the order after split(spmv.j, 32) runs every dependence of spmv forward, within one work item
  decided  isl  on_items(spmv.j.inner) renames the instances of spmv one for one
  decided  isl  the order after on_items(spmv.j.inner) runs every dependence of spmv forward, within one work item
  refuted  loopy-target c code can be generated for spmv after on_items(spmv.j.inner)
  decided  isl  the accumulation into spmv.y is reassociated by on_items(spmv.j.inner), so its result is compared at 'reassoc'
  reason: the parallel tag on spmv.j.inner sits inside a loop whose bound comes from an array (a ragged fiber), and loopy will not put a hardware axis in a domain with a data-dependent parameter. Parallelize an enclosing loop with a size known at launch instead, such as the rows of a CSR product

  y: difference 0 within 1e-06 of each value (approx) -> tested
```

No loopy is involved in the first four lines: `@kernel` is inert, so the body
runs on numpy and the product matches the dense one. `50 valid draws of 50` is
the property tester: it satisfied the scan recurrence by construction rather
than rejecting samples until one happened to fit, which is why the count is 50
and not 3.

The schedule at the bottom of the file is built at import time, and building it
is what checks it. `split(spmv.j, 2)` cuts a row's entries into pieces and
`realize(spmv.y, tree=True)` sums the pieces separately, which reassociates a
floating-point accumulation. That is why the last line allows `1e-06` rather
than zero: the tolerance comes from the classes the types and the `reassoc`
fact state, the weakest of them, `approx` for a `Real` output, not from a
number somebody picked. It is a per-element tolerance,
`eps_class * (|expected| + 1)`, so it is the accuracy claimed for *that* cell of
`y` and does not grow when the matrix does. The difference is said in words
every machine prints alike, `0` here, or `at roundoff`, since the digits of
roundoff are the processor's; `loopty run --verbose` adds the figures, those of
the element that came closest to its own allowance.

The second schedule printed is the design's device schedule, and it is the
interesting failure. Every cast is `decided`: putting the rows on work groups
and the entries on lanes reorders nothing that carries a dependence. What it
cannot survive is code generation, on a device as much as on C, because loopy
will not put a hardware axis inside a loop whose bound comes from an array, and
a CSR row is exactly such a loop. (Written for `"c"` so that the demo needs no
device, it would be refused on C in any case, since C has no hardware axes;
the check names first the limit that retargeting would not remove.) The
schedule says so itself, as a `refuted` fact of kind `buildable` decided by
`loopy-target` with the limit in words as its reason, and raises
`UnbuildableSchedule` if anything asks it for code. The demo builds it only
when `main()` runs; a file that built it at the top level would make
`loopty run` exit 1, with the limit printed again under the fact's `REFUTED`
line, the way `loopty check --table` prints what refutes any fact.
`docs/device-runs.md` is where that was measured; `spmv.rows_parallel()`, one
row per work group, is the schedule for this shape that does build and did run.

### Check it

```console
$ uv run lanky check examples/spmv.py
...
scan_monotone is not proved: true at all 200 points tried here.
spmv (y[r] is in bounds for every instance of y[r] = reduce_sum(...) (spmv.py:114)) holds: isl decided it.
...
spmv (x[col[r, j]] is in bounds by type (col[r, j] : Fin(m))) holds: type decided it.
...
spmv (distinct instances of y[r] = reduce_sum(...) (spmv.py:114) write distinct cells of y) holds: isl decided it.
...
spmv (the traced term computes what the body computes) is not proved: it was only tried on numbers.
...
```

There is one line for each fact. isl is a library that decides questions about whole
numbers. Add `--table` to see the same facts in a table, with file and line:

```console
$ uv run loopty check --table examples/spmv.py
STATUS   BY             WHERE        OWNER          STATEMENT
-------  -------------  -----------  -------------  ---------------------------------------------------------------------------------------------------
decided  isl            spmv.py:81   scan           off[0] is in bounds for every instance of off[0] = 0 (spmv.py:81)
decided  isl            spmv.py:83   scan           off[r + 1] is in bounds for every instance of off[r + 1] = off[r] + cnt[r] (spmv.py:83)
decided  isl            spmv.py:83   scan           off[r] is in bounds for every instance of off[r + 1] = off[r] + cnt[r] (spmv.py:83)
decided  isl            spmv.py:83   scan           cnt[r] is in bounds for every instance of off[r + 1] = off[r] + cnt[r] (spmv.py:83)
decided  isl            spmv.py:81   scan           distinct instances of off[0] = 0 (spmv.py:81) write distinct cells of off
decided  isl            spmv.py:83   scan           distinct instances of off[r + 1] = off[r] + cnt[r] (spmv.py:83) write distinct cells of off
decided  isl            spmv.py:83   scan           every cell of off that off[r + 1] = off[r] + cnt[r] (spmv.py:83) reads was written before the read,
                                                      by off[0] = 0 (spmv.py:81) or itself
decided  isl            spmv.py:71   scan           the source order runs every dependence forward in time
decided  isl            spmv.py:81   scan           no cell of off is stored twice, or read before its store
decided  isl            spmv.py:71   scan           off[0] == 0 and (forall r in Fin(n). off[r + 1] == off[r] + cnt[r])
tested   interpreter    spmv.py:71   scan           the traced term computes what the body computes
tested   property-test  spmv.py:86   scan_monotone  n : Nat, cnt : Fn[Fin(n), Nat], off : Fn[Fin(n + 1), Nat]
                                                    | h0: off(0) == 0
                                                    | hs: forall r in Fin(n). off(r + 1) == off(r) + cnt(r)
                                                    |- forall a in Fin(n + 1), b in Fin(n + 1) where a <= b. off(a) <= off(b)
tested   python         spmv.py:86   scan_monotone  the term computes what the annotations compute
decided  isl            spmv.py:114  spmv           y[r] is in bounds for every instance of y[r] = reduce_sum(...) (spmv.py:114)
decided  isl            spmv.py:114  spmv           val[r, j] is in bounds for every instance of y[r] = reduce_sum(...) (spmv.py:114)
decided  type           spmv.py:114  spmv           x[col[r, j]] is in bounds by type (col[r, j] : Fin(m))
decided  isl            spmv.py:114  spmv           col[r, j] is in bounds for every instance of y[r] = reduce_sum(...) (spmv.py:114)
decided  isl            spmv.py:114  spmv           cnt[r], the length of row r that bounds the loop over j, is in bounds
                                                      for every instance of y[r] = reduce_sum(...) (spmv.py:114)
decided  isl            spmv.py:114  spmv           distinct instances of y[r] = reduce_sum(...) (spmv.py:114) write distinct cells of y
decided  isl            spmv.py:104  spmv           the source order runs every dependence forward in time
decided  type           spmv.py:114  spmv           the accumulation into y[r] over j is approx
tested   interpreter    spmv.py:104  spmv           the traced term computes what the body computes
decided  isl            spmv.py:195  spmv           split(spmv.j, 2) renames the instances of spmv one for one
decided  isl            spmv.py:195  spmv           the order after split(spmv.j, 2) runs every dependence of spmv forward
decided  isl            spmv.py:196  spmv           the accumulation into spmv.y is reassociated by realize(spmv.y, tree=True),
                                                      so its result is compared at 'reassoc'
decided  call           spmv.py:117  solve          after scan(...) in solve: off[0] == 0 and (forall r in Fin(n). off[r + 1] == off[r] + cnt[r])
tested   interpreter    spmv.py:117  solve          the traced term computes what the body computes

27 facts: 22 decided, 5 tested

WITHOUT LEAN: scan_monotone and 18 more rows are not proved. To have Lean prove what it can: pip install "lanky[lean]", and Lean v4.29.1 from elan (elan default leanprover/lean4:v4.29.1).
```

Read the `BY` column.

- `isl` decided the ordinary in-bounds and disjointness obligations, including
  the ragged ones: the bound of the fiber is a parameter and isl answers for
  every value of it. The read that computes the bound is one of them too:
  `cnt[r]` appears nowhere in the body, but the compiled loop over `j` runs to
  it, so it is stated as the length of row `r` and checked like any read.
- `type` decided two. `x[col[r, j]] is in bounds by type` is the indirection:
  the typing rule never called the oracle, because the element type of `col` is
  the index type of `x`. (In another kernel, an index array whose element type
  is shorter than the axis is decided by type too: `fs: Arr[Fin[nf],
  Fin[120]]` read into an axis 240 long gives the reason `fs[f] : Fin(120),
  inside Fin(240)`.) `the accumulation into y[r] over j is approx` is the
  exactness class of the reduction, read off what it sums; `realize` is what
  lowers it to `reassoc`, and that lowering is the fact that later licenses the
  tolerance in the differential run.
- `property-test` established the claim `scan_monotone`. In a checkout with
  `lanky[lean]` installed this row reads `proved lean` instead. loopty does not
  pull the Lean extra, so a plain `uv sync --group dev` here gives the tested
  row.
- `interpreter` tested the last fact of each kernel and of the program, the
  only one about the trace itself: every other row is about the term tracing
  recorded, and this one asks whether that term is the body. The term is run
  by loopty's own interpreter, statement by statement over each statement's
  isl domain, and compared with the body run natively, on the file's
  `example_inputs()` and on three inputs drawn from the declared types. For
  the program the term is the two calls composed. `--json` lists the inputs; a
  body that kept state where tracing does not look would make this row
  `refuted`, with the input and the first cell that differs.
- `isl` decided `scan`'s postcondition too, from the term. A postcondition is
  a claim about the arguments once the kernel has run, and the row before it
  says that no cell of `off` is stored twice, or read before its store: so
  what each statement stores is what `off` holds when `scan` returns, `off[0]
  == 0` and `off[r + 1] == off[r] + cnt[r]` at every `r`, and the claim is
  those two equations. The native runs test it as well, at
  what each of them left in the arguments, and it held after every one,
  which its provenance keeps (`native`).
- `isl` decided the casts of `rows_split`, the schedule the file holds: `lanky
  check` lists a file's schedules under the kernel they schedule, each cast
  decided as its step was taken.
- `call` decided the restatement of that postcondition inside `solve`: every
  call of `scan` leaves it true of what the call passed, so it holds after
  the call `solve` makes. It rests on `scan`'s own fact,
  `postcondition:spmv.scan@69`, and is worth what that is worth. The id names
  `scan`'s definition, the module `spmv` that the file's path gives it, and
  line 69, as lanky names a claim's, so a program that calls a `scan` of
  another file rests on that file's fact, whatever it imported it as, and
  never on a kernel of its own file that happens to share the name. A later
  call of the program may assume it too: `examples/travel.py` has programs
  whose calls' requirements are decided under the postcondition of the call
  before, or checked when the compiled program runs where nothing decides
  them.

`loopty check --table --verbose` prints each oracle and whether it is available first.

To work on one kernel of a file, name it: `loopty check --only spmv examples/spmv.py`
checks the kernels and claims whose name starts with `spmv` and what they use, and
`loopty run --only spmv examples/spmv.py` runs only those. Each says what it left out.
`loopty check --report json` prints the seconds and the budget each checker used on each
kernel, such as the questions isl was asked, as one JSON object
([the format](https://github.com/xywei/lanky/blob/main/docs/check.md#what-a-check-cost)).
Both flags of `loopty check` need the Lanky release after 0.19.0, and the command says so
with an older one.

### Compile and run it

```console
$ uv run loopty run examples/spmv.py
spmv: Schedule(spmv, target='c').split(spmv.j, 2).realize(spmv.y, tree=True)
  y: difference 0 within 1e-06 of each value (approx) -> tested
scan: Schedule(scan, target='c')
  off: difference 0 within 0 (exact) -> tested
solve: Schedule(solve, target='c')
  y: difference 0 within 1e-06 of each value (approx) -> tested
  off: difference 0 within 0 (exact) -> tested

STATUS   BY     WHERE        OWNER  STATEMENT
-------  -----  -----------  -----  -------------------------------------------------------------------------------------
decided  isl    spmv.py:195  spmv   split(spmv.j, 2) renames the instances of spmv one for one
decided  isl    spmv.py:195  spmv   the order after split(spmv.j, 2) runs every dependence of spmv forward
decided  isl    spmv.py:196  spmv   the accumulation into spmv.y is reassociated by realize(spmv.y, tree=True),
                                      so its result is compared at 'reassoc'
tested   loopy  spmv.py:196  spmv   the scheduled run of spmv agrees with the native run to the accuracy its types state
tested   loopy  spmv.py:71   scan   the scheduled run of scan agrees with the native run to the accuracy its types state
tested   loopy  spmv.py:117  solve  the scheduled run of solve agrees with the native run to the accuracy its types state

6 facts: 3 decided, 3 tested

WITHOUT LEAN: 2 rows are not proved. To have Lean prove what it can: pip install "lanky[lean]", and Lean v4.29.1 from elan (elan default leanprover/lean4:v4.29.1).
```

The ragged loop became a genuine CSR loop: a flat buffer, an offsets argument,
and `off[r] + j` as the index. `--emit-code` prints it:

```console
$ uv run loopty run examples/spmv.py --emit-code
...
void spmv(int64_t const n, int64_t const *__restrict__ cnt, int32_t const *__restrict__ col, double const *__restrict__ val, double const *__restrict__ x, double *__restrict__ y, int64_t const *__restrict__ off_cnt)
{
  double acc_j_outer_j_inner;
  int64_t nl_cnt_r;

  for (int64_t r = 0; r <= -1 + n; ++r)
  {
    acc_j_outer_j_inner = (double) (0.0);
    nl_cnt_r = cnt[r];
    for (int64_t j_outer = 0; j_outer <= -1 + loopty_floor_div_int64(1 + nl_cnt_r, (int64_t) (2)); ++j_outer)
      for (int64_t j_inner = 0; j_inner <= ((1 + -1 * nl_cnt_r + 2 * j_outer == 0) ? 0 : 1); ++j_inner)
        acc_j_outer_j_inner = acc_j_outer_j_inner + val[off_cnt[r] + j_inner + j_outer * 2] * x[col[off_cnt[r] + j_inner + j_outer * 2]];
    y[r] = acc_j_outer_j_inner;
  }
}
```

`nl_cnt_r` is the row's count, read once per row; `off_cnt` is the offsets
argument lowering added; `j_outer` and `j_inner` are the two halves of the split,
the outer one outside, so each row is summed in the order the native run sums
it. The kernel never mentioned any of them. `cnt` is an array of `Nat`, which
is 64 bits wide as numpy's integers are, and `col` one of `Fin[m]`, which its
bound keeps to 32.

`scan` agrees exactly, because its output is `Nat` and integer arithmetic is
exact. `spmv` agrees to the last bit as well: the split sums each row in
order, and the tree that `realize` allows for is not built on the C target.
The `loopy` rows are facts like any other: an executor is an oracle of trust
class `test`.

`solve`, the program, is compiled as well, as one kernel. Its term is what its
body does run against placeholders: `scan`'s statements, then `spmv`'s, in the
program's names, with `spmv`'s loop over `r` renamed `r_0` so that two loops
keep two names. The compiled program is compared with the program run
natively, both of its outputs at once. `spmv` declares no offsets, so the
program reads the rows through their own, as `spmv` does alone; the program
parameter called `off` is `scan`'s output and is not taken for them.
`examples/composition.py` composes two kernels with an edge between them, and
an intermediate array the program keeps to itself; `examples/fusion.py` fuses
the two kernels' loops into one, a cast checked on the edge, and then stores
none of the intermediate, computing it where it is read.

### Call it many times, on arrays where they are

`loopty run` and `LoopyExecutor().run` take numpy arrays and `Arr`s, convert
each array into the dtype the kernel reads, check the arguments, and copy the
outputs back. A library that applies one kernel many times wants the build
kept and its arrays left where they are. `schedule.compiled()` builds the
schedule once and returns that call:

```python
import numpy as np
from loopty import Rows, Schedule
from spmv import rows_split, spmv         # examples/spmv.py

spmv_on_host = rows_split.compiled()      # traced, checked, built once
spmv_on_host.dtypes                       # what each array is read as
# {'cnt': dtype('int64'), 'col': dtype('int32'), 'val': dtype('float64'), ...}

off = np.array([0, 2, 3, 3], dtype=np.int32)   # where each row starts
y = np.zeros(3)
spmv_on_host(
    cnt=np.diff(off).astype(np.int64),
    col=Rows(np.array([0, 4, 1], dtype=np.int32), offsets=off),
    val=Rows(np.array([1.0, 2.0, 3.0]), offsets=off),
    x=np.arange(5.0),
    y=y,                                  # written in place
)
```

A ragged argument is a `Rows`: its flat values and its offsets, both kept as
they are. Every array is used as it is, so one in another dtype, or strided,
is refused by name rather than copied:
`the argument col holds int64, and the kernel reads col as int32, the dtype it
stores Fin(m) in. A compiled call does not convert its arguments, which would
be a copy: pass col.astype(np.int32)`.

On a device the call takes the caller's pyopencl queue and device arrays.
It enqueues the kernel on that queue, writes the outputs into the arrays
passed, and copies nothing to the host:

```python
import pyopencl as cl
import pyopencl.array as cla

queue = cl.CommandQueue(context)          # the caller's, reused
spmv_on_device = (
    Schedule(spmv, target="opencl").on_groups(spmv.r).compiled(queue)
)
off_d = cla.to_device(queue, off)
col_d = cla.to_device(queue, np.array([0, 4, 1], dtype=np.int32))
val_d = cla.to_device(queue, np.array([1.0, 2.0, 3.0]))
y_d = cla.zeros(queue, 3, np.float64)
spmv_on_device(
    cnt=cla.to_device(queue, np.diff(off).astype(np.int64)),
    col=Rows(col_d, offsets=off_d),
    val=Rows(val_d, offsets=off_d),
    x=cla.to_device(queue, np.arange(5.0)),
    y=y_d,
)
y_d.get()                                 # waits for the kernel
```

The argument contract is checked where the arrays are: on the device, with
the same messages as on the host, and only a count per check read back. An
array built once and applied many times can be checked once per buffer:
`spmv_on_device.checking_once("col")`, whose contract row then reads
`col: ..., checked on first use of this buffer, assumed unchanged since
(assumed)`. [device-runs.md](device-runs.md#compiled-calls-on-device-arrays)
has the rest.

For a repeated batch, see [bind buffers once and inspect SIMD decisions](host.md).

On the host a call checks its arguments in Python before the kernel runs,
some tens of microseconds, which is more than a small kernel's work. A call
that passes the same arrays as the last one, and whose arguments the
contract reads only for their layout (real arrays and numbers), is not
checked again. A kernel applied many times to arrays refilled in place can
also be prepared: `step = spmv_on_host.prepare(cnt=..., col=..., val=...,
x=x, y=y)` checks that call once and runs it, and calling it, `step()`, runs
the kernel again on the same arrays with no checks at all. The promise is
`checking_once`'s, for every argument: the index arrays, counts and offsets
keep their values.

A compiled call takes any sizes, and a new size costs a call little more
than a size it has seen. What the build can find for every size it finds
when it is compiled: the types of every operation, the accesses whose
bounds the sizes leave open, and the code. A call at new sizes asks only
what those sizes decide, such as whether loop arithmetic beside an `int8`
array leaves it, and a program with an array of its own reuses its build.
A workload whose sizes change with its input (an active set that shrinks
every step, rows whose lengths the data decides) pays the build once.

A call whose kernel has an access the facts leave undecided at its sizes, an
index read from an array whose element type is longer than the axis, say,
checks it by running the body in Python on the arguments first, at every
call. That can cost thousands of times the kernel, so the call says it once,
with a `loopty.backends.compiled.SlowCall` warning naming the access and the fix:
declare the index array's element type as the axis's, or a shorter one.

An index computed in a numpy integer, `x[i + k]` with an `Int` scalar `k` or
`x[idx[i] + 1]`, is decided at the call's sizes and scalars: the call bounds
each operation of the index in the dtype numpy computes it in, and where none
can wrap, the in-bounds facts apply and nothing is replayed. Where one may,
`b[i] + 1` with `b` of `np.int8` elements, the call replays, and the warning
names the operation and the fix: declare `b`'s elements `Fin[m]` or `Int`,
which a call reads in int64.

An access that reads its index from an array the same kernel writes,
`x[idx[i]]` after `idx[i] = ...`, is checked on the values at every call:
the contract checks `idx`'s element type when the call starts, and the body
can change `idx` before the access reads it. The warning says so; compute
`idx` in another kernel and pass it in, and the access is checked once, when
the kernel is built.

## The stencil, and a transformation that is refused

`examples/stencil_skew.py` is one-dimensional Jacobi in time:

```python
@kernel
def jacobi(u: Arr[Fin[nt], Fin[nx], Real]):
    steps = u.dom
    for t in steps:
        row = u.dom[t]
        for i in row:
            if t + 1 < steps.size and i > 0 and i + 1 < row.size:
                u[t + 1, i] = (u[t, i - 1] + u[t, i + 1]) / 2
```

The interior is a plain `if`. Tracing runs the body once per branch (`and`,
`or`, `elif`, `else` and `a if c else b` included) and records each statement
under the conditions of its branch, its guard, which is intersected into the
statement's isl domain where isl can state it (an affine comparison of loop
variables, sizes and integral scalars, as here). The narrowed domain is what
makes `u[t + 1, i]` in bounds: it is only ever written where `t + 1 < nt`. A
condition isl cannot state, such as one that reads an array or compares with
a `Real` scalar, is checked at run time instead, and the facts about the
statement say that its domain is wider than the instances that write. A
condition is a truth value: write the complement of a comparison as a
comparison (`i <= 0`) or with `not`, not with `~`, which is bitwise on a
Python bool and gives `-2` or `-1`.

A sum takes conditions too, in plain Python. The generator's `if` clause says
which points count:

```python
for e in y.dom:
    y[e] = reduce_sum(u[e, n] * w[n] for n in u.dom[e] if active[e, n])
```

The part of the clause isl can state narrows the sum's domain, as a guard
narrows a statement's. The rest, here a read of `active`, stays in the term,
which adds `t if c else 0`: the same bits as skipping the point, and `t` is
computed only where `c` holds, so an index that is valid only there, `x[nbr[e,
k]] ... if nbr[e, k] >= 0`, is never read. A branch inside the term itself
traces as any branch does:

```python
hits[i] = reduce_sum(1.0 if abs(x[i] - nodes[j]) < tol else 0.0 for j in nodes.dom)
```

The trace runs the term both ways and joins the two sums into one whose term
chooses between them; `min(a, b)` and an `if` in a helper the term calls work
the same way. Each such condition doubles the runs, as one in the body does.

The dependences are the classic pair, `(1, 1)` and `(1, -1)`. A rectangular tile
of the `(t, i)` nest cuts both.

```console
$ uv run python examples/stencil_skew.py
native, the 16 by 16 array (first six levels around the spike):
[[0.    0.    0.    1.    0.    0.    0.   ]
 [0.    0.    0.5   0.    0.5   0.    0.   ]
 [0.    0.25  0.    0.5   0.    0.25  0.   ]
 [0.125 0.    0.375 0.    0.375 0.    0.125]
 [0.    0.25  0.    0.375 0.    0.25  0.   ]
 [0.156 0.    0.312 0.    0.312 0.    0.156]]

Schedule(jacobi).tile(jacobi.t, jacobi.i, 8, 8) ->
  IllegalCast: tile(jacobi.t, jacobi.i, 8, 8) illegal: u[t + 1, i] = (u[t, i - 1] + u[t, i + 1]) / 2 (stencil_skew.py:61) at t=0, i=8 writes u[1, 8], read by the same statement at t=1, i=7, scheduled earlier (at nt=16, nx=16, as hinted)
Error: IllegalCast (monotone)
Where: tile(jacobi.t, jacobi.i, 8, 8) at stencil_skew.py:105
Witness: u[t + 1, i] = (u[t, i - 1] + u[t, i + 1]) / 2 (stencil_skew.py:61) at t=0, i=8 -> the same statement at t=1, i=7
Fix: Preserve the dependence direction (for example, skew before tiling or keep the dependent loop sequential).
  witness: u[t + 1, i] = (u[t, i - 1] + u[t, i + 1]) / 2 (stencil_skew.py:61) at t=0, i=8 runs before the same statement at t=1, i=7, where nt=16, nx=16

accepted: Schedule(jacobi, target='c').skew(jacobi.i, by=jacobi.t).tile(jacobi.t, jacobi.i, 8, 8)
  loop nest: jacobi.t.outer jacobi.i.outer jacobi.t.inner jacobi.i.inner
  decided  isl  skew(jacobi.i, by=jacobi.t) renames the instances of jacobi one for one
  decided  isl  the order after skew(jacobi.i, by=jacobi.t) runs every dependence of jacobi forward
  decided  isl  tile(jacobi.t, jacobi.i, 8, 8) renames the instances of jacobi one for one
  decided  isl  the order after tile(jacobi.t, jacobi.i, 8, 8) runs every dependence of jacobi forward

  u: difference 0 within 1e-06 of each value (approx) -> tested
  the native run matches the hand-written sweep: True
```

The pair is the whole point. The statement on line 62 writes `u[1, 8]` at
`t=0, i=8`, and the same statement reads it at `t=1, i=7`; the tiling runs the
second one first, because `i = 7` is in the first tile column and `i = 8` is in
the second. That is a pair of real instances of this kernel at these sizes,
produced by pulling an isl solution back from time space into instance space.
The `witness` under it is the same pair, from the refusal's `instances`; its
`witness` keeps the pair as the ledger records it, by the statement's id,
`S0`, which is how a map per statement names it. No code was generated, and
the schedule the cast was asked of is unchanged, so the demo can go on and ask
for a legal one.

Skewing first turns both dependence vectors non-negative, and then the same tile
is accepted. Four cast facts, all `decided isl`, and the tiled code computes what
the untiled code computes.

Checking and running the file behave the same way as the sparse product:

```console
$ uv run loopty check --table examples/stencil_skew.py
STATUS   BY           WHERE                OWNER   STATEMENT
-------  -----------  -------------------  ------  ----------------------------------------------------------------------------------------------
decided  isl          stencil_skew.py:61   jacobi  u[t + 1, i] is in bounds for every instance of u[t + 1, i] = (u[t, i - 1] + u[t, i + 1]) / 2
                                                     (stencil_skew.py:61)
decided  isl          stencil_skew.py:61   jacobi  u[t, i - 1] is in bounds for every instance of u[t + 1, i] = (u[t, i - 1] + u[t, i + 1]) / 2
                                                     (stencil_skew.py:61)
decided  isl          stencil_skew.py:61   jacobi  u[t, i + 1] is in bounds for every instance of u[t + 1, i] = (u[t, i - 1] + u[t, i + 1]) / 2
                                                     (stencil_skew.py:61)
decided  isl          stencil_skew.py:61   jacobi  distinct instances of u[t + 1, i] = (u[t, i - 1] + u[t, i + 1]) / 2 (stencil_skew.py:61) write
                                                     distinct cells of u
decided  isl          stencil_skew.py:53   jacobi  the source order runs every dependence forward in time
tested   interpreter  stencil_skew.py:53   jacobi  the traced term computes what the body computes
decided  isl          stencil_skew.py:115  jacobi  skew(jacobi.i, by=jacobi.t) renames the instances of jacobi one for one
decided  isl          stencil_skew.py:115  jacobi  the order after skew(jacobi.i, by=jacobi.t) runs every dependence of jacobi forward
decided  isl          stencil_skew.py:116  jacobi  tile(jacobi.t, jacobi.i, 8, 8) renames the instances of jacobi one for one
decided  isl          stencil_skew.py:116  jacobi  the order after tile(jacobi.t, jacobi.i, 8, 8) runs every dependence of jacobi forward

10 facts: 9 decided, 1 tested

WITHOUT LEAN: 9 rows are not proved. To have Lean prove what it can: pip install "lanky[lean]", and Lean v4.29.1 from elan (elan default leanprover/lean4:v4.29.1).
```

```console
$ uv run loopty run examples/stencil_skew.py
jacobi: Schedule(jacobi, target='c').skew(jacobi.i, by=jacobi.t).tile(jacobi.t, jacobi.i, 8, 8)
  u: difference 0 within 1e-06 of each value (approx) -> tested
...
5 facts: 4 decided, 1 tested
```

## Layouts, as a third file

`examples/reshape_layouts.py` is the smaller idea underneath both of the above:
an index type can be *reshaped*, and the reshape is a fact.

```console
$ uv run python examples/reshape_layouts.py
normalize(Fin[n * m]) = (Fin(n), Fin(m))
row-major layout    { [i0, i1] -> [4i0 + i1] : 0 <= i0 <= 2 and 0 <= i1 <= 3 }
column-major layout { [i0, i1] -> [i0 + 3i1] : 0 <= i0 <= 2 and 0 <= i1 <= 3 }

STATUS   BY   WHERE                   OWNER    STATEMENT
-------  ---  ----------------------  -------  --------------------------------------------------------
decided  isl  reshape_layouts.py:3x4  layouts  the row-major layout addresses each cell of the matrix
                                                 exactly once
decided  isl  reshape_layouts.py:3x4  layouts  the column-major layout addresses each cell exactly once
decided  isl  reshape_layouts.py:3x4  layouts  delinearizing a flat address lands inside the matrix
decided  isl  reshape_layouts.py:3x4  layouts  delinearization undoes the row-major layout

4 facts: 4 decided
...
schedule: Schedule(transpose, target='c').split(transpose.i, 2).interchange(transpose.i.outer, transpose.j, transpose.i.inner)
  loop nest: transpose.i.outer transpose.j transpose.i.inner
  decided  isl  split(transpose.i, 2) renames the instances of transpose one for one
  decided  isl  the order after split(transpose.i, 2) runs every dependence of transpose forward
  decided  isl  interchange(transpose.i.outer, transpose.j, transpose.i.inner) renames the instances of transpose one for one
  decided  isl  the order after interchange(transpose.i.outer, transpose.j, transpose.i.inner) runs every dependence of transpose forward
...
  b: difference 0 within 1e-06 of each value (approx) -> tested
```

`Fin[n*m]` normalizes to `Fin[n] x Fin[m]`, a layout is an isl map from index
space to a flat address, and "addresses each cell exactly once" is bijectivity,
which is the same question the schedule checker asks of a reindexing. The
transpose at the bottom is split and interchanged, and both steps are cast facts.

## A domain that is not a box, as a fourth file

`examples/pairs.py` stores one value per pair of particles, the points of the
lower triangle, in an array whose type is that triangle:
`f: Arr[Where[i: Fin[n], j: Fin[n], j < i], Real]`. `Where` takes binders,
which Python reads as slices, and then the comparisons that cut their box;
`f.dom` runs over `i` and `f.dom[i]` over the `j` below it. An array for it is
built over the kernel's declared domain, with its sizes by name and a layout:

```python
TRIANGLE = pairs.arg_types["f"].domain
f = Arr.zeros(TRIANGLE, n=6, storage="packed")
```

A standalone declaration can use the same binders before a kernel exists.
`declare_domain` evaluates its function in Lanky's symbolic name scope.

```python
from loopty import Fin, Where, declare_domain

TRIANGLE = declare_domain(lambda: Where[i: Fin[n], j: Fin[n], j < i])
f = Arr.zeros(TRIANGLE, n=6, storage="packed")
```

```console
$ uv run python examples/pairs.py
6 particles, 15 pairs
f box: 36 cells for 15 pairs
f packed: 15 cells for 15 pairs, f[i, j] at i*(i - 1) // 2 + j
...
```

The ledger decides every in-bounds obligation over the triangle itself, not
over the box: the column read `f[k, p]` under `k > p` is in, and `f[p, p]`
would be out. The layout is a schedule step, `Schedule(pairs).pack(pairs.f)`, that
changes no fact about the kernel; `loopty run` compiles both layouts and compares
each with the native run. The packed step says where a cell is: `f[i, j] is at
i*(i - 1) // 2 + j, and each row starts where the one before it ends`.

### Packed storage without a lookup table

`pack` turns `f[i, j]` into a formula, for every size, where the domain has one. The
same step serves these domains, and more with rows of the same kind:

| Domain | `f[...]` is stored at |
| --- | --- |
| `Where[i: Fin[n], j: Fin[n], j <= i]`, rows by the larger index | `i*(i + 1) // 2 + j` |
| `Where[m: Fin[n], j: Fin[n], m <= j]`, rows by the smaller index | `m*(2*n + 1 - m) // 2 + j - m` |
| `Where[b: Fin[boxes], i: Fin[n], j: Fin[n], j <= i]`, one triangle for each box | `b*(n*(n + 1) // 2) + i*(i + 1) // 2 + j` |
| `Where[i: Fin[n], j: Fin[n], k: Fin[4], j <= i]`, blocks of four | `i*(2*i + 2) + j*4 + k` |

The order of the binders is the order of storage. The generated C, OpenCL and CUDA
code has no index array and no extra argument, and the compiler turns the formula
into one step of a pointer. In C, `Schedule(pairs, target="c").pack(pairs.f)` writes
`f[(i * (i + -1)) / 2 + j]`.

isl decides, for every size, that each row is an interval with ends that are one
expression of the sizes and the indices before. Exact arithmetic with polynomials
decides that each row starts where the one before it ends. That such rows use every
place of the buffer once is a theorem about all row starts, `rows_covered_once` in
`lanky.known`, proved in Lean. A domain without such rows, a band cut off at both corners or
a union of pieces, keeps the table of row starts that `pack` used before, filled when
the kernel is called. `Schedule.compile_c` does not fill that table, and works with the
formula alone.

## A kernel that calls a kernel, as a fifth file

`examples/calls.py` calls a kernel inside another kernel's loop, as Python
calls a function. `dot` declares the sort of what it returns, `-> Real`,
which makes it a rule: it returns its value and writes nothing, and a call
of it is that value. `A[i]` is the row of `A`, as in numpy:

```python
@kernel
def dot(a: Arr[Fin[n], Real], b: Arr[Fin[n], Real]) -> Real:
    return reduce_sum(a[k] * b[k] for k in a.dom)

@kernel
def matvec(A: Arr[Fin[m], Fin[n], Real], x: Arr[Fin[n], Real], y: Arr[Fin[m], Real]):
    for i in y.dom:
        y[i] = dot(A[i], x)
```

The call is inlined: `dot`'s loop is a sum of `matvec`'s statement at every
`i`, and the compiled kernel is one loop nest.

```console
$ uv run python examples/calls.py
native: matvec agrees with A @ x: True
...
the term of matvec, with dot inlined at calls.py:100:
  for every i: y[i] = sum over k of A[i, k]*x[k]
  dot's a is A[i]
  dot's b is x
...
```

What `dot`'s contract checks of each call natively, `matvec` owes at every
`i`: `loopty check --table examples/calls.py` has the row `A[i], the row passed to dot
as a, is in bounds wherever dot is called at calls.py:100`, decided by isl.
The same file applies firedrake's quadrature rule to an integrand,
`integrate(lambda q: PHI[q, j] * PHI[q, k])`, per element of a mesh.

## Calling a library function

For a real cell, `loopty.math.abs(x[i])` uses the same operation as
Python's `abs(x[i])`. Both preserve the comparison class of the output.
Use `hypot` for length when directly squaring the coordinates could overflow.
Use `asinh` for inverse hyperbolic sine, even near zero.

```python
from loopty.math import asinh, hypot

@kernel
def distances(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real], z: Arr[Fin[n], Real]):
    for i in x.dom:
        z[i] = asinh(hypot(x[i], y[i]))
```

The Python reference uses `numpy.hypot` and `numpy.arcsinh`. The C and OpenCL
targets use their own library functions. Rounding can differ in the last
bits, so Loopty compares both results at the `approx` class.

`loopty.math` has numpy's elementary functions, each numpy's natively and the
target's compiled. A kernel for a Helmholtz-type problem needs Bessel and
Hankel functions, which numpy has not and the targets' libraries have:
glibc's `jn` and `yn` on C, pyopencl's `bessel_jn` and `bessel_yn` on
OpenCL. `loopty.math` has `bessel_j` and `bessel_y` of an integer order,
and `expm1` and `log1p`, and `loopty.ir.library` has `hankel1`, written in
Python as `bessel_j + 1j * bessel_y`:

```python
from loopty.ir.library import hankel1
from loopty.math import bessel_j

@kernel
def outgoing(r: Arr[Fin[n], Real], j0: Arr[Fin[n], Real], h1: Arr[Fin[n], Complex]):
    for i in r.dom:
        j0[i] = bessel_j(0, r[i])
        h1[i] = hankel1(1, r[i])
```

Natively `bessel_j` is scipy's `jv`; scipy is optional, and only the native
run needs it. Compiled it is the library's, which rounds otherwise than
scipy does, so a statement that calls one, and an array that reads what one
wrote, is compared with the native run at the `approx` class, whatever its
sort asks for.

`@library` declares one of your own: the symbol each target calls, and a
Python body that computes the same function, which is the native run and the
reference the compiled run is compared with. The annotations are sorts, as a
kernel's are:

```python
import scipy.special
from lanky.prelude import Real
from loopty import library

@library(c="tgamma", c_float32="tgammaf", opencl="tgamma", within=1e-13)
def gamma(x: Real) -> Real:
    """The gamma function."""
    return scipy.special.gamma(x)
```

- `c=` and `opencl=` name the symbol each target calls, and `c_float32=` and
  `opencl_float32=` the single-precision one. On C the symbol is declared
  from the sorts after `math.h`; `c_include=` names another header. On
  OpenCL, `opencl_include=` names a file the compiler finds, such as
  pyopencl's `pyopencl-bessel-j.cl`, and `opencl_source=` a file of your own,
  whose text goes into the kernel.
- `within=` is the agreement the symbol owes the body, `|a - b| <= within *
  (|b| + 1)` per value, at most the `approx` class's `1e-6`.
- Each refusal says what to write: `bessel_j takes an integer n; got a
  Real`, `gamma has no OpenCL implementation; give @library(opencl=...)`
  when one is missing, or a single-precision symbol for a `float32`
  argument. A claim cannot name a library function yet (`a claim cannot
  state bessel_j yet; state it of the kernel's outputs`), and an array
  function cannot call one.

## What to try next

- Break something. Change the stencil's guard from `i > 0` to `i >= 0` and
  re-check. The in-bounds fact for `u[t, i - 1]` turns `refuted`,
  `loopty check --table` prints `6 facts: 1 assumed, 4 decided, 1 refuted` and then
  `REFUTED jacobi at ...: u[t, i - 1] is in bounds for every instance of u[t + 1, i] = (u[t, i - 1] + u[t, i + 1]) / 2 (stencil_skew.py:61)`
  with the cell that escapes under it, first as isl's tuple,
  `witness: (0, -1)`, then named, at the sizes isl read it off at:
  `cells u[t, i - 1] reaches are cells u has, except [a0=0, a1=-1] at [nt=2, nx=2]`.
  It exits 1. The JSON has the same cell as `witness_text`, with the isl
  question beside it. The faithfulness fact turns `assumed`: the body now
  reads in front of `u` on every input, natively as well, so there was nothing
  to compare, and its reason says so.
- Hide some state from the tracer. In the stencil, keep a count in a list of
  lists: `acc = [[0.0]]` before the loops, `acc[0][0] += 1.0` at the top of
  the inner loop, and divide by `acc[0][0]` instead of by 2. Tracing looks one
  level into a container and sees no change, so the term divides by 1.0. The
  `trace-faithful` fact is `refuted` on the example input, and lanky prints
  the input, the first cell that differs and both values:
  `counterexample: {'input': 'example_inputs()', 'cell': 'u[1, 7]', 'body': 0.125, 'term': 1.0}`.
- Ask for a tiling before the skew in your own kernel and read the witness.
- Ask for the diamond instead of the skew:
  `Schedule(jacobi).affine("{ [t, i] -> [a, b] : a = t + i and b = t - i }")`,
  then `.tile(jacobi.loops.a, jacobi.loops.b, 4, 4)`, the two loops the map
  makes, named under `loops` since no line of the file binds them. For the
  stencil both are accepted and compute
  what the untiled kernel computes, though the map reaches only the points
  where `a` and `b` have the same parity; `.strides` shows the loop that
  counts its steps over them. Write the map with `i + t` first and read the
  witness. `examples/wavefront_acoustic.py` does both for a pair of
  statements, where the tiling is refused until each statement gets a map of
  its own, named on its tuple: `S0[t, i] -> ...; S1[t, i] -> ...`.
- Compare two traversals of the same acoustic diamond tiles. In
  `source_order_diamond_schedule`, `tile_image` takes the coordinates for
  each write, the tile sizes, and `within=(t, i)`. Adjacent inner iterations
  then access neighboring array elements. Run
  `python examples/wavefront_acoustic.py --bench --nt 256 --nx 65536 --tile-side 32 --repeats 5`.
  The benchmark checks both fields against the untiled output before timing
  each compiled variant on fresh inputs.

  | Time levels × points | Two fields | Untiled | Wavefront | Diamond along (a, b) | Diamond along (t, i) |
  | --- | ---: | ---: | ---: | ---: | ---: |
  | 128 × 8192 | 16 MiB | 1.03 ms | 1.20 ms | 8.58 ms | 2.03 ms |
  | 256 × 65536 | 256 MiB | 39.56 ms | 41.79 ms | 168.57 ms | 63.65 ms |

  These are best-of-five warm compiled calls on one CPU thread per experiment,
  using the same CPU class, C compiler (GCC 16.2), Loopy 2025.2, and 32 × 32
  diamond tiles for both rows. The wavefront used 8 × 128 tiles. The second
  problem occupied eight times the last-level cache available to a core.
  Keeping source order sped up the diamond traversal by 2.65× there. The
  wavefront and untiled kernels both finished sooner.
- In `examples/pairs.py`, change the column's condition from `k > p` to
  `k >= p` and re-check. `f[k, p]` now reaches the diagonal, which is a cell of
  the box and not of the triangle, and the fact is `refuted` with the witness
  on it.
- Add `--json out.json` to `lanky check` and read the provenance: the witness,
  the isl question, and the rendered explanation are all in there.
- `uv run loopty run examples/spmv.py --emit-code` to see the C.
- `uv run loopty run examples/spmv.py --target opencl` on a machine without
  pyopencl. `--target` *retargets* every schedule in the file, re-checking each
  cast against the new target, and says by name which ones it could not; it
  does not quietly run a C-pinned schedule on C and call it a device run.
- Write a claim for an obligation that came back `assumed`, and install
  `lanky[lean]` to try to prove it.
- Derive a streaming loop from a sum. In `examples/attention.py`,
  `split(sliding_window.o.j, 4)`, `running(sliding_window.o.j.outer,
  keep=("O", "l"))` and `offset(sliding_window.s, by=running_max, keep="m")`
  turn attention as the math says it into FlashAttention's loop, and
  `streamed.listing()` prints it. [streaming.md](streaming.md) says what each
  step owes and who decides it.

## Where things are

| what | where |
|---|---|
| index types, layouts, isl sets | `src/loopty/ir/idx.py` |
| runtime arrays, dense and ragged | `src/loopty/ir/arr.py` |
| polyhedral domains, their layouts | `src/loopty/ir/domain.py` |
| the Term IR | `src/loopty/ir/term.py` |
| tracing a body | `src/loopty/ir/trace/__init__.py` |
| elementary functions, numpy's in both runs | `src/loopty/math.py` |
| functions of a target's library, with a Python reference | `src/loopty/ir/library.py` |
| constant tables a kernel reads | `src/loopty/ir/table.py` |
| a program's term, composed from its calls | `src/loopty/ir/compose/__init__.py` |
| a kernel called in a kernel's loop, inlined | `src/loopty/ir/calls.py` |
| facts that travel: hypotheses decided by isl | `src/loopty/verify/hypotheses.py` |
| footprints and dependences | `src/loopty/ir/flow.py` |
| typing rules, the facts | `src/loopty/verify/typing/__init__.py` |
| the isl oracle and its witnesses | `src/loopty/verify/oracle.py` |
| lowering to loopy | `src/loopty/backends/lower/__init__.py` |
| transformations as casts | `src/loopty/schedule/schedule.py` |
| a sum split, kept running and offset: streaming, derived | `src/loopty/schedule/streaming/__init__.py` |
| running and differential testing | `src/loopty/backends/executor.py` |

Everything above runs on the C target, which is what a laptop has. The same
kernels and the same schedules on real OpenCL devices, with the commands and the
transcripts, are in [device-runs.md](device-runs.md) and under
[device-runs/](device-runs/). The loopy and islpy interactions that cost
debugging time, and the local workarounds for them, are in
[loopy-notes.md](loopy-notes.md).

All twenty demos, with every console block regenerated mechanically by
`scripts/refresh_example_outputs.py`, are in
[../examples/README.md](../examples/README.md). The blocks in *this* file come
from the same script, some of them elided where marked with `...`; run the
commands if you want the whole thing.

The ledger, the statuses and the oracle protocol belong to
[lanky](https://github.com/xywei/lanky); its own quickstart walks through a file
of claims.
