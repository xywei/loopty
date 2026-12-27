# Canonical Loopty Recipes

One clean, modern way (v0.10+) for each common pattern — whether you are writing
a new kernel or porting an existing solver. Every snippet below uses top-level
`loopty` imports for core kernels and schedules, and `loopty.perf.tools` for
inspection, parity, benchmarking, autotuning, and tracing (see
[layers](layers.md)).

## 1. Generic `DType` / `Const` kernels with `dims` and `Arr[n, m, T]`

Import scalar types (`Real`, `Nat`, `Int`, `Bool`, `Complex`) and symbolic
dimension tokens (`dims`) directly from `loopty`. `Arr[n, m, T]` is shorthand
for `Arr[Fin[n], Fin[m], T]`, and `for i, j in out.dom:` unpacks multi-axis
domains directly:

```python
import numpy as np
from loopty import Arr, Const, DType, Real, Schedule, dims, kernel

n, m = dims("n m")
T = DType("T", default=Real, kind="inexact")

@kernel
def axpy_2d(
    x: Arr[n, m, T],
    y: Arr[n, m, T],
    out: Arr[n, m, T],
    alpha: T,
    add_bias: Const[bool] = False,
):
    for i, j in out.dom:
        out[i, j] = alpha * x[i, j] + y[i, j] + (1.0 if add_bias else 0.0)
```

One `Schedule(axpy_2d, target="opencl")` auto-dispatches across `float32`,
`float64`, `complex64`, `complex128`, and `Const` values — or bind eagerly with
`sched[np.float32]` / `sched.specialize(T=np.float32, add_bias=True)`.

## 2. All five reductions share generator syntax

`reduce_sum`, `reduce_min`, `reduce_max`, `argmin`, and `argmax` all accept
generator expressions over `Fin[n]` or array domains:

```python
from loopty import Arr, Int, Real, argmax, argmin, dims, kernel, reduce_max, reduce_sum

n, m = dims("n m")

@kernel
def row_stats(a: Arr[n, m, Real], totals: Arr[n, Real], best: Arr[n, Int]):
    for i in totals.dom:
        totals[i] = reduce_sum(a[i, j] for j in a.dom[i])
        if a.dom[i].size > 0:
            best[i] = argmax(a[i, j] for j in a.dom[i])
        else:
            best[i] = -1
```

`argmin(dom, lambda j: ...)` and `argmax(dom, lambda j: ...)` remain supported
as well.

## 3. Count-free CSR with `Ragged("fam")` and zero-copy index dtypes

Use `Ragged("csr")` instead of passing a separate `cnt: Arr[Fin[n], Nat]`
parameter. At launch time, pass `Rows(values, offsets=offsets)`.

`Fin[m]` and `Distinct[Fin[m]]` index arrays natively accept `int32`, `int64`,
and `uint32` without GPU `.astype(...)` copies; synthetic CSR offsets accept
both `int32` and `int64`:

```python
from loopty import Arr, Fin, Ragged, Real, Rows, Schedule, dims, kernel, reduce_sum

n, m = dims("n m")

@kernel
def spmv(
    col: Arr[n, Ragged("csr"), Fin[m]],
    val: Arr[n, Ragged("csr"), Real],
    x: Arr[m, Real],
    y: Arr[n, Real],
):
    for r in y.dom:
        y[r] = reduce_sum(val[r, j] * x[col[r, j]] for j in val.dom[r])
```

A row may be empty, and `val.dom[r].size` is that row's length, so the guard of
Sec. 2 works on a ragged row as written. isl reads the guard: the minimum below
is proved to have a term at every row it is taken at, and the compiled code
computes the length from the offsets, as the loop over the row does. Natively
the length is a Python `int`.

```python
from loopty import reduce_min

@kernel
def row_min(val: Arr[n, Ragged("csr"), Real], low: Arr[n, Real]):
    for r in low.dom:
        if val.dom[r].size > 0:
            low[r] = reduce_min(val[r, j] for j in val.dom[r])
        else:
            low[r] = 0.0
```

`== 0`, `j + 1 < val.dom[r].size` and arithmetic such as
`reduce_sum(...) / val.dom[r].size` work the same way, for a named family and
for the counts-array form `Arr[n, Fin[cnt], Real]`. isl states such a guard
only when the row is a loop variable: at `val.dom[r + 1]` the guard is
tested at run time only, and does not prove that a minimum under it has a
term. The row must be one of the array's: `val.dom[r + 1].size` at the last
`r` is an in-bounds finding, whatever form the offsets take, and the native
run raises `IndexError` there. In a sum's `if` clause a length is read only
where it bounds a loop the sum runs in, as in `for j in val.dom[r] if j + 1 <
val.dom[r].size`; any other test on it goes on the statement. A row's length
cannot yet appear in an index:
`val[r, val.dom[r].size - 1]` is refused, with the loop to write instead.
Nor can a length pick a row: `b.dom[a.dom[r].size]`, under any name and at
any depth of the index, is refused; write the lengths to an array in a kernel
of their own, before this one, and pick the row by that array.

## 4. Loop-scoped `scratch()` and `.cache_local()`

Declare per-iteration temporary storage directly inside a loop with
`scratch((k,), T)` (or `scratch((k,), Real)`) — no outer scratch parameter
needed. On OpenCL, stage reused tiles into `__local` memory with
`.cache_local(...)`:

```python
from loopty import Arr, Const, Real, Schedule, dims, kernel, reduce_sum, scratch

n, m = dims("n m")

@kernel
def staged_dot(
    a: Arr[n, m, Real],
    b: Arr[n, m, Real],
    out: Arr[n, Real],
    k: Const[int] = 16,
):
    for i in out.dom:
        buf = scratch((k,), Real)
        for j in buf.dom:
            buf[j] = a[i, j] * b[i, j]
        out[i] = reduce_sum(buf[j] for j in buf.dom)

# Stage a tiled global operand in OpenCL __local memory:
# sched = Schedule(k, target="opencl").tile(...).cache_local(k.a, ...)
```

## 5. Portable CPU + GPU scheduling (`parallel_for` and `parallel_reduce`)

Avoid hand-written `if is_gpu: ... else: ...` schedule branches. Both
`parallel_for` and `parallel_reduce` accept `device="auto" | "cpu" | "gpu"` or
a PyOpenCL `Device` / `CommandQueue` / `Context`:

```python
# Portable 1D or 2D work-group mapping with automatic WG shrink fallback:
sched_2d = Schedule(axpy_2d, target="opencl").parallel_for(
    (axpy_2d.i, axpy_2d.j), device="auto", fallback="shrink"
)

# Portable work-group reduction over dense or ragged CSR rows:
sched_spmv = (
    Schedule(spmv, target="opencl")
    .on_groups(spmv.r)
    .parallel_reduce(spmv.j, device="auto")
)
```

## 6. One-line cached launches (`Schedule.launch`)

`Schedule.launch(queue, ..., checking_once=..., auto_events=True)` caches
compilation weakly per OpenCL context, collects pending `cla.Array.events`,
attaches the returned `cl.Event` to all output arrays, and handles zero-size
(`size == 0`) launches natively via a no-op marker event:

```python
# Static index/CSR buffers: pass checking_once so contract checks run once per buffer
evt = sched_spmv.launch(
    queue,
    col=Rows(col_d, offsets=off_d),
    val=Rows(val_d, offsets=off_d),
    x=x_d,
    y=y_d,
    checking_once=("col", "val"),
    auto_events=True,
)
```

If you mutate a `checking_once` buffer in place, call
`loopty.invalidate_checked(buf)` before the next launch. Repeating uncached
device checks on the same live OpenCL buffer more than 3 times emits a one-time
`PerformanceWarning` (opt out with `checking_once=...` or
`LOOPTY_NO_PERF_WARNINGS=1`).

For multi-phase `@kernel` compositions that need a global barrier between phases,
use `launch_plan` from `loopty`:

```python
from loopty import launch_plan

plan = launch_plan(
    Schedule(my_program, target="opencl"),
    after=my_program.stage_one,
    schedules=[
        lambda s: s.parallel_for(my_program.stage_one.i, device="auto"),
        lambda s: s.parallel_for(my_program.stage_two.j, device="auto"),
    ],
)
evt = plan.launch(queue, ..., checking_once=("idx",))
```

## 7. Inspect, verify, benchmark, autotune, and trace (`loopty.perf.tools`)

All diagnostic and tuning utilities live in `loopty.perf.tools` (kept strictly
separate from core so `import loopty` stays lightweight):

```python
from loopty.perf.tools import (
    bench,
    check_against_native,
    compare_schedules,
    inspect,
    trace_launches,
    tune,
)

# 1. Inspect generated code, __local/__private bytes, barriers, and occupancy:
print(inspect(sched_spmv, queue=queue))

# 2. Verify numerical parity against the native Python body without mutating inputs:
check_against_native(sched_spmv, col=..., val=..., x=..., y=..., queue=queue, strict=True)

# 3. Time one schedule or compare candidates side by side (median/IQR + roofline):
res = bench(sched_spmv, col=..., val=..., x=..., y=..., queue=queue)

# 4. Device-keyed persistent autotuning (replaces manual grid sweeps):
best = tune(
    spmv,
    candidates={"wg32": lambda s: s.on_groups(spmv.r).parallel_reduce(spmv.j, 32),
                "wg64": lambda s: s.on_groups(spmv.r).parallel_reduce(spmv.j, 64)},
    inputs=dict(col=..., val=..., x=..., y=...),
    queue=queue,
)

# 5. Record host/device time and contract-check overhead across a multi-kernel step:
with trace_launches(queue, profile=True) as tr:
    sched_spmv.launch(queue, ..., checking_once=("col", "val"))
print(tr.summary())
```

## 8. One kernel, many right-hand sides (`batch`)

Write the kernel for one right-hand side and let `batch` add the axis:

```python
import numpy as np
from loopty import Arr, Fin, Ragged, Schedule, dims, kernel, reduce_sum

box, mode, shift = dims("box mode shift")

@kernel
def translate(
    near: Arr[box, Ragged("list"), Fin[box]],
    by: Arr[box, Ragged("list"), Fin[shift]],
    T: Arr[shift, mode, mode, np.float64],
    src: Arr[box, mode, np.float64],
    dst: Arr[box, mode, np.float64],
):
    for b, i in dst.dom:
        dst[b, i] = reduce_sum(
            T[by[b, e], i, j] * src[near[b, e], j]
            for e in near.dom[b] for j in dst.dom[b]
        )

many = translate.batch("rhs", 8)        # src[box, mode, 8], dst[box, mode, 8]
many.shared_arrays                      # frozenset({'T', 'by', 'near'})
plan = Schedule(many, target="c").parallel(many.b).simd(many.rhs)
```

- **Tables stay as they are.** Arrays that say where to read or how long a row is,
  and operators such as `T`, are shared. `shared_arrays=("near", "by", "T")` says it by
  hand, and every other array gets the axis.
- **Where the axis goes.** It is the last one, for SIMD. `layout="leading"` makes it the
  first one.
- **`"K"` in place of `8`** leaves the number open. `plan.vectorize(many.rhs, 8)` then
  takes strips of eight and a remainder.
- **The result** comes from the operations of one call for each side, in the same order.
  With arrays of `Real.exact` (`from loopty import Real`) it also has the same bits, on
  the C target and on OpenCL. For other arrays, such as `np.float64`, a compiler may fuse
  a product and a sum, which rounds once, and the last bits may then differ from the C
  target and from a launch for each side. OpenCL compilers may do that by default, and
  so may the C compiler after `with_host_isa()` or `compile_c()`.
- **More than one loop nest** has a loop over the axis in each, and `many.rhs` is all of
  them. A step that takes one loop, such as `interchange`, wants `many.rhs[0]`.

`plan.interchange(many.e, many.rhs, accumulate=True)`, before the tags, runs the axis
inside the sum, so that each entry of `T` is loaded once for all lanes.
