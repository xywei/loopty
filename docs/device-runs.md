# Device runs

loopty's C target compiles and runs locally, which is what the test suite uses.
This note records what happened when the same demos were compiled for
`lp.PyOpenCLTarget` and run on real OpenCL devices on 2026-09-18, and what the
compiled device runs agreed with.

The runs happened on a private remote compute host. Nothing here names it: the
devices are described by vendor and model class, which is what a reader needs to
judge the evidence, and the logs under `docs/device-runs/` have had the run
directory replaced with `<run>`.

The schedules are written here as loopty 0.4 spells them, by handle (see the
CHANGELOG's migration table). The runs used the earlier spelling of the same
steps, `tag(r="g.0")` or `split("j", 32, inner="j_in")`, and the logs and the
loopy messages quoted below keep the loop names those runs made: a split's
halves were `j_out` and `j_in` where they are now `j_outer` and `j_inner`.

## Devices

Two device classes, one physical machine, selected explicitly through
`PYOPENCL_CTX` rather than letting pyopencl choose. A run whose device nobody
wrote down is not evidence of anything.

| tag | platform | device | driver / build |
|---|---|---|---|
| `h200-cuda` | NVIDIA CUDA, `OpenCL 3.0 CUDA 13.3.44` | NVIDIA H200 NVL, GPU, 132 compute units, `cl_khr_fp64` | driver 610.43.02 |
| `pocl-epyc-cpu` | Portable Computing Language, `OpenCL 3.0 PoCL 7.0 ... LLVM 19.1.7, SLEEF` | AMD EPYC 9335, CPU, 128 compute units, `cl_khr_fp64` | PoCL 7.0 |

Software: Python 3.13.15, numpy 2.5.3, pymbolic 2025.1, islpy 2025.2.5,
loopy 2025.2, pyopencl 2026.1.4, lanky 0.1.0.dev0, loopty 0.1.0.dev0, in a fresh
virtual environment holding nothing but those. The islpy ceiling matters: loopy
2025.2 calls `Aff.is_equal` and `BasicMap.is_bijective`, which islpy 2026.2
removed, so the ceiling in `pyproject.toml` (then `islpy<2026`, now
`islpy<2026.2`) is what lets the skewed stencil compile at all.

Every result below is identical on the two device classes. That is worth saying
plainly: nothing loopty did depended on the device, and the one refusal below is
loopy's, not the hardware's.

### Guarded reductions on PoCL 7.0 and 7.1 CPU devices

The later 0.4 release gate found a PoCL 7.0 CPU optimizer error in a serial
loop over four rows. PoCL 7.1 on a CPU with LLVM 21.1.8 reproduced it.
The following kernel runs as one work item with `m = 2`, `n = 4`,
`a = [0.5, 0.25]` and an initially zero output.

```c
__kernel void guarded_sum(int m, int n, __global const double *x,
                          __global const double *a, __global double *y)
{
    for (int i = 0; i < n; ++i)
        if (x[i] > 0.0) {
            double acc = 0.0;
            for (int j = 0; j < m; ++j)
                acc += a[j] * (2.0 * x[i]);
            y[i] = acc;
        }
}
```

| `x` | Expected output | Optimized PoCL CPU output |
|---|---|---|
| `[1, -2, 3, 0]` | `[1.5, 0, 4.5, 0]` | `[1.5, 0, 0, 0]` |
| `[-1, 2, 3, 4]` | `[0, 3, 4.5, 6]` | `[0, 0, 4.5, 6]` |

The Intel CPU runtime agreed with the native result in the release gate.
Building with `-cl-opt-disable` also produced the expected outputs on both
affected PoCL versions. Loopty tries the driver before the first build on it and
supplies that flag where it is needed
([known faults](compiler-faults.md)). The device check is
`tests/test_hoist.py::test_guarded_sum_on_an_opencl_device`.
The original release-gate investigation includes a smaller OpenCL C reproducer.
[Loopty issue #331](https://github.com/xywei/loopty/issues/331)

## Compiled calls on device arrays

`LoopyExecutor.run` takes numpy arrays: it copies them to the device, runs,
and copies the outputs back. A library that keeps its arrays on a device
calls a compiled call instead. `schedule.compiled(queue)` builds the schedule
once for the context of the caller's queue, and each call enqueues the kernel
on that queue on the arrays passed:

```python
import pyopencl as cl
import pyopencl.array as cla
from loopty import Rows, Schedule

queue = cl.CommandQueue(context)            # the caller's, reused
schedule = Schedule(p2p, target="opencl").on_groups(p2p.t)
p2p_on_device = schedule.compiled(queue)    # traced, checked, built once

p2p_on_device(
    cnt=cnt_d, x=x_d, y=y_d, q=q_d,
    lst=Rows(lst_d, offsets=offsets_d),     # a ragged argument
    contribution=Rows(contribution_d, offsets=offsets_d),
    pot=pot_d,                              # written in place
)
```

- Arguments are passed by name (or positionally via `launch()`). The outputs
  are written into the arrays passed, and `__call__` returns them by name.
- Dense OpenCL arrays accept **zero-copy non-zero buffer offsets and strided
  views** (element-aligned positive or negative strides) via lazy variant
  specialization, without copying. Arrays are not implicitly converted across
  unrelated dtypes (`p2p_on_device.dtypes`), except that `Fin[m]` /
  `Distinct[Fin[m]]` index arrays natively accept **`int32`, `int64`, and
  `uint32`** via lazy variant dispatch (eliminating GPU `.astype(int32)`
  copies). Anything else or an array from another context is refused by name.
- A ragged argument is a `Rows` of device arrays (or count-free
  `Ragged("fam")` in modern kernels; see [Canonical recipes](idioms.md)).
  Arguments of one family may share one offsets array. Synthetic CSR offsets
  accept both **`int32` and `int64`** via lazy variant dispatch; declared
  offsets follow their sort (`Nat`, 64-bit).
- Zero-size launches (`size == 0` along any launch domain) are handled natively
  by enqueuing a no-op OpenCL marker waiting on `wait_for`, attaching it to
  output arrays when `auto_events=True`, and returning the `cl.Event`.
- For day-to-day device calls, prefer
  `schedule.launch(queue, ..., checking_once=("lst",), auto_events=True)`:
  it caches compilation weakly per OpenCL context, collects pending
  `cla.Array.events`, attaches the returned `cl.Event` onto every output
  array, and returns the `cl.Event` directly. Calling `compiled(...)` returns
  once the kernel is enqueued, with `wait_for=` and `last_event`. Read an
  output after waiting for the event, or with `.get()`, which waits.
- `LoopyExecutor(queue=queue).run(...)` runs numpy arrays on that queue.
  Without a queue, the runs of a process share one context, made the first
  time it is needed. A child process made by `fork` makes its own on first
  use and never runs on its parent's.

### Large arrays

Sizes, loop counters and the addresses made of them are 64 bits wide in C, OpenCL and
CUDA, so an array may have more than 2^31 cells. OpenCL and CUDA keep an integer in 32
bits where isl proves that it fits. Say how large the sizes get, and the whole address
does:

```python
import numpy as np
from loopty import Arr, Fin, Schedule, dims, emit_code, kernel

n, m = dims("n m")

@kernel
def double(a: Arr[Fin[n], Fin[m], np.float32], y: Arr[Fin[n], Fin[m], np.float32]):
    for i, j in y.dom:
        y[i, j] = 2 * a[i, j]

wide = Schedule(double, target="cuda:sm_80")
print(emit_code(wide))     # long const m, ... y[m * i + j]

small = wide.assume(double.n <= 4096).assume(double.m <= 4096)
print(emit_code(small))    # int const m, ... y[m * i + j]
```

A call checks what the schedule assumes, and a larger array is refused:
`assumes n <= 4096 of its sizes, and here n = 5000`. Fixed sizes such as `Fin[64]` need
no assumption. The bound that counts is the one on the product: with `n` and `m` up to
65,536 the sizes stay `int`, and their product is taken in 64 bits. If you launch the
printed text yourself, nothing checks the sizes but you.

`loopty.verify.address_reader.read_addresses(small)` reads the text back and lists each
address that may leave its type, `()` here. WebAssembly has 32-bit memory and refuses
larger arrays.

### The argument contract, on the device

The contract a call owes the term (`loopty.ir.contract`) is checked where the
arrays are, with the host's messages. Only one count per check comes back,
read after a single wait. A refused call reads back the few values its
message names.

| check | on the device |
|---|---|
| an element of `Fin[m]` in range, of `Nat` non-negative | one reduction counting elements outside bounds the host evaluates from the sizes |
| an index array has an integral dtype | its dtype; a float array is refused without reading it |
| an element of `Bool` is 0 or 1 | one reduction |
| `Distinct[Fin[m]]` | an atomic count of hits into `m` zeroed cells, then their maximum |
| ragged rows: offsets start at 0, never decrease, end at the values' length, agree with the counts | one reduction |
| two ragged arguments of a family, or an offsets argument beside one | one reduction where they are not one buffer |
| no two arguments share storage where the kernel writes either | buffer extents, on the host |
| scalars, sizes and shapes | the host, by the checks `run()` makes (`loopty.ir.contract.shape_checks`) |

The checks are plain pyopencl reductions and elementwise kernels. They wait
for the data, so a checked call waits for the queue before it launches.
`p2p_on_device.checking_once("lst", "cnt")` (or
`schedule.launch(queue, ..., checking_once=("lst", "cnt"))`) checks those
arguments the first time a call passes a buffer for them and assumes them
unchanged afterwards (if you mutate a buffer in place, call
`loopty.invalidate_checked(buf)`). Repeatedly launching the exact same OpenCL
index/CSR buffer (>3 times) without `checking_once` emits a one-time
`PerformanceWarning` (opt out with `checking_once=...` or
`LOOPTY_NO_PERF_WARNINGS=1`). A new array, a new companion array or new sizes
is checked again. The contract rows say which: `p2p_on_device.contract` lists
`lst: rows laid out by its offsets, rows as long as cnt says, in bounds,
checked on first use of this buffer, assumed unchanged since (assumed)`,
where an argument checked at every call reads `(tested)`.

A kernel with a checked point (a program whose later call's contract is
checked between the calls) reads its flag of four bytes after the launch.
It raises the error `run()` raises, after the calls before the point have
written their outputs, as natively.

### What a compiled call on a device does not do

- An argument over a polyhedral domain is refused; `run()` takes it.
- `run()` replays the body on the host where its argument values decide
  whether an access stays in bounds. A device call would have to copy
  every argument there, so it refuses such a call and says so. A C call
  replays as `run()` does.
- Where a program's later call is refused at the call's sizes, `run()` runs
  the program up to that call. A compiled call refuses before it runs
  anything; the same holds where a program's array would have a negative
  length.

The tests are `tests/test_compiled.py`. Its device part ran on a PoCL 7.0
CPU device (Intel Xeon, Ivy Bridge class) with pyopencl 2026.1.4 and loopy
2025.2. The compiled call agreed with the native run, with `run()` and with
the same p2p loops written in plain loopy, and each device refusal matched
the host's message.

## The three commands, per demo

`python FILE`, `lanky check FILE` and `loopty run FILE --target opencl` were run
for each of `examples/reshape_layouts.py`, `examples/spmv.py` and
`examples/stencil_skew.py`. All nine exited 0 on both devices
(`docs/device-runs/h200-cuda-commands.log`,
`docs/device-runs/pocl-epyc-cpu-commands.log`).

One thing about that third command is easy to misread, so it is recorded here
rather than left to be rediscovered. `--target opencl` only reaches kernels that
no schedule in the file mentions. The demo files build their schedules with
`target="c"`, because the C target is what the local suite can compile, and
`loopty run` honours the target a schedule was built for. So
`loopty run examples/spmv.py --target opencl` put `scan` on the device and ran
`spmv` on the C target, and `loopty run examples/stencil_skew.py --target opencl`
ran `jacobi` on the C target. The exit code is 0 and the ledger is right, but the
flag did less than its name suggests.

That is why the device evidence below comes from
`docs/device-runs/device_demos.py`, which rebuilds the demos' own schedules with
`target="opencl"` and runs them. It is a driver, not a test: it takes the demo
modules as they are and only changes the target.

## What ran on a device, and what it agreed with

Each case compares the compiled device run against the demo's own Python body on
the same inputs, at the tolerance the exactness class states. Seven of eight
cases pass on both devices; the numbers below are byte-identical between the two.

One caveat about the tolerance column, and about the transcripts under
[device-runs/](device-runs/): these runs predate the change that made the
tolerance per element, `eps_class * (|expected| + 1)`, rather than one number
scaled by the 1-norm of the whole output. The differences are what they were;
the tolerances a rerun would print are smaller, and every verdict here is
unchanged, because each difference is at least six orders of magnitude inside
even the new allowance. The logs are kept as they were written rather than
retouched.

| case | schedule | output | difference | tolerance | verdict |
|---|---|---|---|---|---|
| spmv, split and realize | `split(spmv.j, 2).realize(spmv.y, tree=True)` | `y` | 5.55e-17 | 2.46e-06 (`approx`) | agrees |
| spmv, rows across groups | `on_groups(spmv.r)` | `y` | 2.78e-17 | 2.46e-06 (`approx`) | agrees |
| scan | identity | `off` | 0 | 0 (`exact`) | agrees, bitwise |
| stencil, skewed and tiled | `skew(jacobi.i, by=jacobi.t).tile(jacobi.t, jacobi.i, 8, 8)` | `u` | 0 | 1.55e-05 (`approx`) | agrees, bitwise |
| reshape, blocked transpose | `split(transpose.i, 2).interchange(transpose.i.outer, transpose.j, transpose.i.inner)` | `b` | 0 | 6.6e-05 (`approx`) | agrees, bitwise |
| reshape, row-major view | identity | `mat` | 0 | 6.6e-05 (`approx`) | agrees, bitwise |
| reshape, column-major view | identity | `mat` | 0 | 6.6e-05 (`approx`) | agrees, bitwise |
| spmv, the design note's device schedule | `on_groups(spmv.r).split(spmv.j, 32).on_items(spmv.j.inner).realize(spmv.y, tree=True)` | | | | **refused by loopy** |

The spmv product was also checked against the dense matrix written out by hand,
not only against the traced body: on the device, `max |y - A x| = 5.551e-17` over
a six-row random CSR matrix, which is one unit in the last place of the largest
entry. The blocked transpose was checked as `b == a.T` exactly, and came back
`True`.

Two things in that table are the point of the exercise. The stencil's skewed and
tiled schedule reproduces the Jacobi sweep *bitwise* on a GPU, which is what a
cast that only permutes instances should do; and the two spmv schedules that
reassociate the accumulation land at 1e-17, comfortably inside the reassociation
tolerance they asked for rather than at it. The `reassoc` allowance is not being
consumed.

The illegal cast is still refused with its witness when the target is a device,
which is the other half of the claim. Verbatim, from the device run:

```
tile(t,i,8,8) illegal: instance S0[t=6, i=8] writes u[7, 8] read by
S0[t=7, i=7] scheduled earlier
witness: (('S0', {'t': 6, 'i': 8}), ('S0', {'t': 7, 'i': 7}), {'nt': 16, 'nx': 16})
```

## The one failure: the design note's spmv device schedule

> **v0.9+ update:** Parallel work-group reductions over ragged CSR rows are
> now supported natively via
> `Schedule(spmv, target="opencl").on_groups(spmv.r).parallel_reduce(spmv.j, device="auto")`,
> which lowers the ragged reduction into a static-width strided partial sum and
> `__local` halving tree. The historical note below records why manually
> tagging `spmv.j.inner` directly on `l.0` is refused by Loopy.

The design note specifies

```python
Schedule(spmv).on_groups(spmv.r).split(spmv.j, 32).on_items(spmv.j.inner).realize(spmv.y, tree=True)
```

one work group per row, the entries of a row across the lanes of that group.
loopty accepts it. All nine cast facts come back `decided` by isl: each step is a
bijection on statement instances, each new order runs every dependence forward,
and the reassociation is licensed because the accumulation is `reassoc` rather
than `exact`. The schedule then does not reach a device, because loopy will not
generate code for it. Verbatim:

```
FAILED: LoopyError
Reduction over 'j_out, j_in' contains both parallel and sequential inames.
It must be split (using split_reduction_{in,out}ward) before code generation.
```

`docs/device-runs/reduction_probe.py` follows that up, and the answer is that
loopy's own remedy does not rescue it either. Five attempts, same on both devices
(`docs/device-runs/h200-cuda-reduction-probe.log`):

1. `on_groups(spmv.r)` alone: **runs**, agrees at 2.78e-17.
2. `on_groups(spmv.r).on_items(spmv.j)`, the whole ragged reduction across lanes, without
   splitting: refused by `StaticValueFindingError`, "a numeric maximum was not
   found for PwAff `[n, nl_cnt_r] -> { [(nl_cnt_r)] : n > 0 and nl_cnt_r > 0 }`".
   A work-group axis needs a static extent and a row's length is data.
3. the design note's schedule unmodified: the `LoopyError` above.
4. the same, plus `lp.split_reduction_outward(knl, "j_out")`: loopy now builds
   exactly the tree that was asked for, a 32-wide local accumulator reduced in
   five stages, and then refuses it: "Domain number 1 has a data-dependent
   parameter `nl_cnt_r` and contains parallel inames `j_in`. This is not allowed
   (for now)."
5. the same, plus `lp.split_reduction_inward(knl, "j_in")`: the same refusal.

So the obstacle is not the mixed-tag reduction, which is a fixable shape; it is
that loopy 2025.2 does not put a hardware axis inside a domain whose bound comes
from an array. The ragged inner loop of a CSR product is exactly such a domain:
its bound is `cnt[r]`, reflected as the parameter `nl_cnt_r`. The parenthesis in
loopy's own message, "for now", says this is a restriction rather than a
principle.

What this does and does not mean:

- It is **not** a loopty bug in the checker. loopty's answer, that the schedule is
  a legal cast, is the right answer about the transformation; the refusal is a
  code-generation limit downstream of it.
- It **is** a gap between what loopty accepts and what it can run, and it is now
  detected. `schedule.py` asks a third question of every accepted step, about
  the target rather than about meaning: a parallel tag inside a domain whose
  bound comes from an array, or a reduction split across parallel and sequential
  inames, produces a `refuted` fact of kind `buildable` decided by
  `loopy-target` with the reason in words, and `UnbuildableSchedule` is raised
  as soon as anything asks the schedule for code. The measurement in this
  document is where both limits come from. What that check does *not* do is
  model the backend: it knows these two limits, and the others met later in
  code generation alone (a hardware axis on a reduction nested in another, the
  other reductions loopy will not realize, loopy's rules for numbering and
  sharing hardware axes, loops it unrolls or vectorizes without a numeric
  length, hardware axes on the C target, and loop orders loopy cannot keep;
  see notes 11, 14 and 6 in `docs/loopy-notes.md`), and no others, so a
  schedule it passes can still fail in code generation for a reason nobody has
  met.
- `examples/spmv.py` keeps this schedule behind `device_schedule()`, whose
  docstring now says what was measured here: it does not run on a device either.
  The demo prints its decided casts and the refused `buildable` fact side by
  side. `spmv.rows_parallel()` is the schedule for this shape that does build.

What does work on a device for a ragged product is one row per work group,
`on_groups(spmv.r)`, with the row's entries summed sequentially inside the group. That
ran, and it agreed.

## 2026-10-11: three examples of sumpy, firedrake and grudge kernels, on the PoCL CPU device

`docs/device-runs/demo_gaps.py` runs `examples/layer_potential.py`,
`examples/quadrature.py` and `examples/sum_factorization.py` on PoCL 7.0's CPU
device, with the GPU hidden from the process, each
compiled for `target="opencl"` and compared with the example's own body
(`docs/device-runs/pocl-cpu-demo-gaps.log`):

| case | schedule | output | difference | tolerance | verdict |
|---|---|---|---|---|---|
| sumpy's QBX tile, complex `log` and `real` | `split(single_layer.t, 16).tag({single_layer.t.outer: "g.0", single_layer.t.inner: "l.0"}).split(single_layer.s, 256).prioritize(single_layer.s.outer, single_layer.t.inner)` | `out` | 1.11e-16 | 1.49e-06 (`approx`) | agrees |
| P1 mass, constant tables in `__constant` memory | `split(mass_action.c, 32).tag({mass_action.c.outer: "g.0", mass_action.c.inner: "l.0"})` | `yl` | 1.73e-18 | 1e-06 (`approx`) | agrees |
| two passes fused on the element and the row | `fuse(weak_derivative.along_r.a, weak_derivative.along_s.a)` | `w` | 9.23e-16 | 1.03e-06 (`approx`) | agrees |

The first is sumpy's own schedule of `LayerPotential` for a CPU device,
written as sumpy writes it. On a device the sources' outer loop outside the
work items' loop changes nothing in the code: every work item adds its own
target's sum, 256 sources at a time, in order. The tests of `loopty.math` that
need pyopencl, the generated complex functions and a device run of them, pass
on the same device and are skipped in CI.

The review of the same day reran the driver on the same device, with the same
numbers, and found two things CI could not: a complex table did not build on
OpenCL (pyopencl writes its values as calls, which a `__constant` array cannot
be initialized by), and is now an array of the kernel's own, agreeing to the
bit; and pyopencl's complex `sqrt` takes the other side of the branch cut for a
`-0.0` imaginary part, `+2j` for `sqrt(complex(-4, -0.0))` where numpy gives
`-2j`, which the differential refutes (#196). The OpenCL tests of
`tests/test_table.py` and `tests/test_math.py` pass there.

## 2026-10-11: PyOP2's assembly loop, its updates atomic, on the PoCL CPU device

`docs/device-runs/scatter_atomic.py` takes `examples/assembly.py` to PoCL 7.0's
CPU device, with the GPU hidden from the process
(`docs/device-runs/pocl-cpu-scatter-atomic.log`). The kernel calls FFC's
`mass_ffc` per cell and adds the cell's matrix applied to `u` into its
nodes, `y[cell[c, a]] += ...`, and the driver runs two schedules of it, each
compiled for `target="opencl"` and compared with the example's own body on
PyOP2's two triangles and on two meshes of the unit square, where many work
items add into one node at once (Sun et al.'s split assumes the cells a
multiple of four, which the two triangles are not):

| case | schedule | mesh | `y`: difference | tolerance | verdict |
|---|---|---|---|---|---|
| PyOP2's GPU split | `assume(mass_action.nc >= 1).atomic(mass_action.y).split(mass_action.c, 32).tag({mass_action.c.outer: "g.0", mass_action.c.inner: "l.0"})` | 2 cells | 0 | 1.13e-06 (`approx`) | agrees |
| | | 8 192 cells | 1.08e-19 | 1e-06 (`approx`) | agrees |
| | | 131 072 cells | 1.02e-20 | 1e-06 (`approx`) | agrees |
| Sun et al.'s split, from C | `assume(mass_action.nc % 4 == 0).atomic(mass_action.y).split(mass_action.c, 4).tag(mass_action.c.inner, "ilp")` | 8 192 cells | 1.08e-19 | 1e-06 (`approx`) | agrees |
| | | 131 072 cells | 6.78e-21 | 1e-06 (`approx`) | agrees |

Each update is loopy's compare-and-swap loop on the bits of the double,
`atom_cmpxchg((__global long *) &(y[...]), ...)`, with `y` declared `__global
volatile double *`. The differences are the reassociation of each node's sum,
far inside the tolerance. Without `atomic(mass_action.y)` the split is refused with the
node PyOP2's two triangles share, and the driver compiles it anyway, with
loopy directly, to show what the refusal is about: the updates race, and `y`
comes out wrong by up to 48% of its largest value on the squares (the
numbers change from run to run, as a race does). `loopty run examples/assembly.py --target opencl` runs the
example's own schedule there, retargeted from C, and agrees.

## Reproducing

```bash
uv venv --python 3.13 .venv          # loopty is not tested on 3.14 yet
uv pip install -e ../lanky -e . pyopencl
python -c "import pyopencl as cl; [print(i, p.name, [d.name for d in p.get_devices()]) for i, p in enumerate(cl.get_platforms())]"
PYOPENCL_CTX=<platform>:<device> python docs/device-runs/device_demos.py
PYOPENCL_CTX=<platform>:<device> python docs/device-runs/reduction_probe.py
```

Both drivers find the checkout by walking up from their own directory, or take
`LOOPTY_REPO`. Neither one needs the test suite, and neither imports pyopencl
until a device is actually asked for.

## Files

| file | what it holds |
|---|---|
| `device-runs/device_demos.py` | the driver: the demos' schedules rebuilt for `target="opencl"` |
| `device-runs/reduction_probe.py` | the five attempts at the design note's spmv schedule |
| `device-runs/h200-cuda-commands.log` | the nine `python` / `lanky check` / `loopty run` runs, GPU |
| `device-runs/h200-cuda-device-demos.log` | the device driver, GPU |
| `device-runs/h200-cuda-reduction-probe.log` | the reduction investigation, GPU |
| `device-runs/pocl-epyc-cpu-*.log` | the same three, PoCL on the CPU |
| `device-runs/demo_gaps.py` | the driver of 2026-10-11: three examples on a device |
| `device-runs/pocl-cpu-demo-gaps.log` | that driver, PoCL on the CPU |
| `device-runs/scatter_atomic.py` | the driver of the assembly loop: atomic updates on a device, and the race without them |
| `device-runs/pocl-cpu-scatter-atomic.log` | that driver and `loopty run --target opencl`, PoCL on the CPU |

The device-demos and reduction-probe logs each open with a `NoSuchEntryError`
traceback from `pytools.persistent_dict`. That is loopy's transformation cache
missing on a cold run, not a failure; it reaches the log because stderr and
stdout are captured together. The real refusals are the `RESULT:` and `FAILED:`
lines.


## A workgroup-local hexahedron plane

The opt-in `workgroup` benchmark runs the first two tensor-product matrix
passes from `examples/hexahedra.py`. One workgroup owns a fixed field,
element and k-plane. The r pass writes one binary64 value per (j, i) lane
into an n-by-n local array. All lanes reach the local fence before the s pass
reads the completed column. The checker examines released Loopy's linearized
kernel, including both accumulator initializations and updates, the owner of
each cell, and the barrier's position and fence. The compiler decision rests
on the two kernels' tested trace-to-native witnesses. This scope covers
contiguous binary64 arrays at positive fixed sizes with at least two nodes
per axis.

For the measurement below, both variants used the same workgroup mapping and
disabled floating-point contraction. Each output matched a native run of
the two original Python kernels. The device was an NVIDIA H200 NVL, with
Loopy 2025.2 and islpy 2025.2.5. The inputs had 32 elements, 3 fields, and
4 nodes per axis. Times cover generation and OpenCL program build, and the
median device span over seven batches of ten calls after three warmups.
Loopy code-generation and PyOpenCL program caching were disabled for the
comparison. Driver caches can still influence build time.

| r and s passes | Launches | Build (ms) | Device (µs) | Global intermediate | Local bytes per group |
| --- | ---: | ---: | ---: | ---: | ---: |
| Separate | 2 | 83.4 | 10.78 | 49,152 bytes | 0 |
| Workgroup-local | 1 | 42.4 | 5.71 | 0 | 128 |

The local variant removes the intermediate global store and its later reads.
The byte counts describe allocations. The benchmark did not collect hardware
traffic counters. To repeat it, select an fp64 OpenCL device with
`PYOPENCL_CTX` and run:

```sh
PYOPENCL_NO_CACHE=1 python benchmarks/hexahedra.py workgroup --order 3 --elements 32 --warmup 3 --reps 7 --batch 10
```
