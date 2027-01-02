# The Zen of Loopty

*With apologies to Tim Peters (PEP 20).*

```text
Write the math, not the machine.
Derive the algorithm with a proof; schedule the hardware with ISL.
Parameters are the contract; body locals are yours.
Transform to go fast; never hand-roll what a schedule can prove.
Fuse by composition, not by copy-paste.
Slice what is dead; prove what you drop.
One kernel, many shapes; one math spec, many targets.
Specify in Real; lower precision with a proof.
The schedule is the control panel, never a black box.
When the oracle says no, listen — never route around it.
Search may propose anything; only the checker accepts.
Let the schedule own the arena; never pass scratch by hand.
Specialize with a guard; fall back with a proof.
Measure the hardware; do not guess from presets.
Model the whole solver before tuning one loop.
Check the contracts before you celebrate the timing.
Cut kernels at the math, never at the plumbing.
Bind external libraries with a contract; never hand-roll ctypes glue.
If you need hand-written C glue, the compiler is missing a primitive.
```

The aphorisms above are not decoration. Each one corresponds to a concrete
habit that keeps numerical code small, checkable, and portable across C,
OpenCL, CUDA, and freestanding WebAssembly — whether you are a human author
or a coding agent.

Below are the ten patterns that matter most in day-to-day Loopty code.

---

## 1. Keep signatures I/O-only; declare temporaries in the body

> *Parameters are the contract; body locals are yours.*

A caller cares about inputs and outputs, not how many intermediate arrays a
kernel allocates along the way. Passing temporary workspaces through the
parameter list leaks implementation details into every call site and blocks
later contraction.

**Don't:**

```python
import numpy as np
from loopty import Arr, Fin, dims, kernel, reduce_max, reduce_sum
from loopty.math import exp

n, m = dims("n m")

# Passing internal temporaries through the caller signature leaks implementation details.
@kernel
def row_softmax_bad(
    x: Arr[Fin[n], Fin[m], np.float32],
    m_buf: Arr[Fin[n], np.float32],
    exps: Arr[Fin[n], Fin[m], np.float32],
    out: Arr[Fin[n], Fin[m], np.float32],
):
    for i in m_buf.dom:
        m_buf[i] = reduce_max(x[i, j] for j in x.dom[i])
    for i, j in exps.dom:
        exps[i, j] = exp(x[i, j] - m_buf[i])
    for i in out.dom:
        inv = np.float32(1.0) / reduce_sum(exps[i, j] for j in exps.dom[i])
        for j in out.dom[i]:
            out[i, j] = exps[i, j] * inv
```

**Do (The Loopty Way):**

```python
import numpy as np
from loopty import Arr, Fin, Schedule, dims, kernel, reduce_max, reduce_sum
from loopty.math import exp

n, m = dims("n m")

@kernel
def row_softmax(
    x: Arr[Fin[n], Fin[m], np.float32],
    out: Arr[Fin[n], Fin[m], np.float32],
):
    m_buf: Arr[Fin[n], np.float32]
    exps: Arr[Fin[n], Fin[m], np.float32]
    for i in m_buf.dom:
        if x.dom[i].size > 0:
            m_buf[i] = reduce_max(x[i, j] for j in x.dom[i])
    for i, j in exps.dom:
        exps[i, j] = exp(x[i, j] - m_buf[i])
    for i in out.dom:
        if exps.dom[i].size > 0:
            inv = np.float32(1.0) / reduce_sum(exps[i, j] for j in exps.dom[i])
            for j in out.dom[i]:
                out[i, j] = exps[i, j] * inv

# Fuse row passes, then let ISL prove m_buf collapses to a scalar register
# and exps shrinks from [n, m] to a single row [m].
sched = (
    Schedule(row_softmax, target="c")
    .fuse(row_softmax.i[0], row_softmax.i[1], row_softmax.i[2])
    .contract(row_softmax.m_buf, lambda i: 0)
    .contract(row_softmax.exps, lambda i, j: j)
)
```

Body-level `name: Arr[...]` keeps the signature clean, runs natively in Python
with automatic allocation, and exposes handles (`row_softmax.m_buf`,
`row_softmax.exps`) directly to `Schedule.contract` and `Schedule.cache_local`.
See [Local values & arrays](locals.md).

---

## 2. Write the math once; tile, contract, and quantize in the schedule

> *Write the math, not the machine. Transform to go fast; never hand-roll what a schedule can prove.*

Hand-tiling loops, hardcoding `DIM = 384`, or manually unpacking quantized
weights inside `@kernel` destroys readability, freezes the kernel to one shape
and one target, and forces you to re-prove every index formula by hand.

**Don't:**

```python
import numpy as np
from loopty import Arr, Fin, kernel

# Hardcoded shape, hand-tiled loops, and baked-in machine layout inside @kernel.
@kernel
def linear_bad(
    X: Arr[Fin[64], Fin[384], np.float32],
    W_packed: Arr[Fin[96], Fin[24], Fin[4], Fin[16], np.uint8],
    W_scale: Arr[Fin[96], Fin[4], np.float32],
    Y: Arr[Fin[64], Fin[384], np.float32],
):
    for mb in Fin[16]:
        for nb in Fin[96]:
            for mi in Fin[4]:
                for ni in Fin[4]:
                    acc = np.float32(0.0)
                    for kb in Fin[24]:
                        for ki in Fin[16]:
                            acc += X[4 * mb + mi, 16 * kb + ki] * (
                                np.float32(W_packed[nb, kb, ni, ki]) - np.float32(64.0)
                            )
                    Y[4 * mb + mi, 4 * nb + ni] = acc * W_scale[nb, ni]
```

**Do (The Loopty Way):**

```python
import numpy as np
from loopty import Arr, Fin, Schedule, dims, kernel, reduce_sum

M, K, N = dims("M K N")

@kernel
def linear(
    X: Arr[Fin[M], Fin[K], np.float32],
    W: Arr[Fin[N], Fin[K], np.float32],
    Y: Arr[Fin[M], Fin[N], np.float32],
):
    for m, n in Y.dom:
        Y[m, n] = reduce_sum(X[m, k] * W[n, k] for k in X.dom[m])

# Quantize and lower to Relaxed-SIMD W7A8 in the schedule:
qsched = Schedule(linear, target="wasm").quantize("W", scheme="W7A8")
packed_w = qsched.pack_weights(w_fp32)
q_act = qsched.quantize_activations(x_fp32)

# Or schedule the exact same @kernel for a GPU or tiled CPU:
cpu_sched = Schedule(linear, target="c").tile(linear.m, linear.n, 16, 16)

# Lift a single-RHS MATVEC into a register-tiled GEMM without duplicating @kernel:
# batch() shares the matrix A, which every right-hand side reads.
many = matvec.batch("rhs", K, layout="trailing")
gemm_sched = Schedule(many, target="c").tile(many.i, many.rhs, 8, 8)

# Split complex kernels into SoA (re, im) for pure real SIMD/FMA, or fold
# centrosymmetric 1D/ND contractions to halve FLOPs per folded axis (2x/4x/8x):
# (call it with the complex arrays, or without a copy as x=(x_re, x_im)):
soa_sched = Schedule(cmatvec, target="c").split_complex()
sym_sched = Schedule(matvec, target="c").fold_symmetric(matvec.j, parity="even_odd")

# Derive recurrences / Clenshaw / Horner / EFTs / minimax / Clifford from textbook
# @kernels via the loopty.derive API or pipeable rules, then compact
# recurrence history into shift registers with Schedule.ring_buffer + compile_c():
from loopty import derive
from loopty.derive import FourierCosSin, rules

az_recipe = rules.clenshaw("out", axis="m", family=FourierCosSin)
d = derive(azimuthal_t2e) | az_recipe
d.audit()  # refuses a refuted fact; d.explain() says what is tested or assumed

az_fn = (
    d.schedule(target="c")
    .ring_buffer("u", "t", mode="registers")
    .ring_buffer("v", "t", mode="registers")
    .compile_c()
)
```

One 3-line `@kernel` serves as your NumPy reference, your quantized Wasm
Relaxed-SIMD kernel, your tiled CPU kernel, and your GPU kernel. Every packing
bijection, non-overflow bound, and tiling cast is checked before codegen. See
[Pipelines & quantization](pipelines-and-quantization.md).

---

## 3. Fuse by composition, not by copy-paste

> *Fuse by composition, not by copy-paste.*

Copy-pasting a reduction body to bolt on a bias, residual add, or activation
epilogue creates parallel implementations that drift apart the first time a
formula changes.

**Don't:**

```python
import numpy as np
from loopty import Arr, Fin, dims, kernel, reduce_sum
from loopty.math import fmax

m, k, n = dims("m k n")

# Copy-pasting the whole matmul body just to fuse a ReLU + bias epilogue.
@kernel
def matmul_bias_relu_copy(
    A: Arr[Fin[m], Fin[k], np.float32],
    B: Arr[Fin[k], Fin[n], np.float32],
    bias: Arr[Fin[n], np.float32],
    out: Arr[Fin[m], Fin[n], np.float32],
):
    for i, j in out.dom:
        out[i, j] = fmax(
            reduce_sum(A[i, t] * B[t, j] for t in A.dom[i]) + bias[j],
            np.float32(0.0),
        )
```

**Do (The Loopty Way):**

```python
import numpy as np
from loopty import Arr, Fin, dims, fuse_kernels, kernel, reduce_sum
from loopty.math import fmax

m, k, n = dims("m k n")

@kernel
def matmul(
    A: Arr[Fin[m], Fin[k], np.float32],
    B: Arr[Fin[k], Fin[n], np.float32],
    tmp: Arr[Fin[m], Fin[n], np.float32],
):
    for i, j in tmp.dom:
        tmp[i, j] = reduce_sum(A[i, t] * B[t, j] for t in A.dom[i])

@kernel
def bias_relu(
    tmp: Arr[Fin[m], Fin[n], np.float32],
    bias: Arr[Fin[n], np.float32],
    out: Arr[Fin[m], Fin[n], np.float32],
):
    for i, j in out.dom:
        out[i, j] = fmax(tmp[i, j] + bias[j], np.float32(0.0))

# ISL proves `tmp` can be contracted into registers with zero intermediate HBM traffic.
fused = fuse_kernels(matmul, bias_relu, buffer="tmp", name="matmul_bias_relu")
```

If an intermediate buffer cannot be safely eliminated (for example, because a
downstream stage reads across rows), `fuse_kernels` refuses with a
`FusionError` naming the exact conflicting access. For chains of three or more
stages, use `fuse_chain`.

---

## 4. Compose multi-stage `@kernel`s and let `Schedule` color the arena

> *Let the schedule own the arena; never pass scratch by hand.*

When wiring multi-stage models or solvers, manually declaring every intermediate
workspace, computing byte offsets, and writing a C wrapper to call stage `0`,
stage `1`, stage `2` is where subtle aliasing bugs and unverified glue creep in.

**Don't:**

```python
# Manually allocating every stage buffer, computing byte offsets, and
# gluing compiled kernels together with a hand-written C driver string.
entry_glue = """
void run_model(float *x, float *w1, float *w2, float *out, float *arena) {
    float *h1 = arena + 0;        // hope 4096 floats is enough!
    float *h2 = arena + 4096;     // hope nothing aliases h1!
    stage_a(x, w1, h1);
    stage_b(h1, h2);
    stage_c(h2, w2, out);
}
"""
```

**Do (The Loopty Way):**

```python
from loopty import Arr, Fin, Real, Schedule, dims, kernel

seq, d = dims("seq d")

# Declare intermediates as body locals inside one multi-stage @kernel.
# No manual offsets, no hand-written C glue, and zero-loopy default C99 builds.
@kernel
def mlp_forward(
    x: Arr[Fin[seq], Fin[d], Real],
    w1: Arr[Fin[d], Fin[d], Real],
    w2: Arr[Fin[d], Fin[d], Real],
    out: Arr[Fin[seq], Fin[d], Real],
):
    h1: Arr[Fin[seq], Fin[d], Real]
    h2: Arr[Fin[seq], Fin[d], Real]
    stage_a(x, w1, h1)
    stage_b(h1, h2)
    stage_c(h2, w2, out)

sched = Schedule(mlp_forward, target="c")
arena = sched.arena_plan(sizes={"seq": 64, "d": 256}, alignment=16)
assert arena.verify_disjoint()  # Graph-colored lifetimes proved non-overlapping

compiled_c = sched.compile("c", preset="cpu_fast")       # zero-loopy persistent-cached C99
# compiled_cl = sched.compile_opencl(queue, shape_hints={"seq": 64, "d": 256})
# cuda_drv = sched.emit_cuda_driver(shape_hints={"seq": 64, "d": 256})
# mod = sched.compile_wasm(shape_hints={"seq": 64, "d": 256}, relaxed_simd=True)
```

`Schedule` tracks every body-local buffer across sub-`@kernel` calls, colors
non-overlapping lifetimes into a single aligned arena, verifies disjointness,
and compiles directly to zero-`loopy` C99, AOT `.so`/`.a`/Wasm bundles
(`loopty.aot`), PyOpenCL, or CUDA. See [Step 7](step-7.md) for a full 6-layer
transformer built with zero lines of C.

---

## 5. Slice dead work with ISL proofs, not ad-hoc forks

> *Slice what is dead; prove what you drop.*

Many models and solvers only read a narrow slice of their final output — token
`0` (`[CLS]`) in a sequence classifier, the last token during prefill, or an
interior subdomain. Forking the whole pipeline to manually strip dead rows is
error-prone and breaks parity with the full specification.

**Don't:**

```python
# Forking the 6-layer encoder into a separate hand-edited "cls_only_encoder"
# and hoping you narrowed every layer's token bounds without dropping a
# key/value row that attention still reads.
```

**Do (The Loopty Way):**

```python
from loopty import Schedule
from loopty.pipeline.blocks import encoder_stack

stack = Schedule(
    encoder_stack(
        "encoder",
        n_layers=6,
        d_model=384,
        d_ff=1536,
        seq_len=28,
        norm="layernorm",
        activation="gelu",
        pre_norm=False,
    )
)
out_name = stack.outputs[-1]

# ISL propagates output demand {token 0 only} backward through every stage,
# peels the final layer, and proves every dropped slice is mathematically dead.
pruned, report = stack.prune_dead_slices(
    {out_name: {0: (0, 1)}},
    size_hints={"T": 28, "D": 384, "D_ff": 1536},
)
print(f"Pruned {len(report.pruned_stages)} stages ({100 * report.flop_reduction_ratio:.2f}% FLOP cut)")
```

Because ISL propagates exact read/write relations backward across every stage,
keys and values still needed by attention stay intact while dead query and MLP
rows are provably eliminated.

---

## 6. Specialize with a guard; fall back with a proof

> *One kernel, many shapes; one math spec, many targets. Specialize with a guard; fall back with a proof.*

Vectorized and packed fast paths often require clean divisibility (`N % 16 == 0`)
or a minimum problem size. Assuming those preconditions silently inside the
kernel body turns arbitrary caller shapes into out-of-bounds bugs.

**Don't:**

```python
import numpy as np
from loopty import Arr, Fin, dims, kernel

(N,) = dims("N")

# Silent assumption that N is a multiple of 16; crashes or drops tail elements otherwise.
@kernel
def scale_bad(x: Arr[Fin[N], np.float32], a: np.float32, y: Arr[Fin[N], np.float32]):
    for b in Fin[N // 16]:
        for lane in Fin[16]:
            y[16 * b + lane] = a * x[16 * b + lane]
```

**Do (The Loopty Way):**

```python
import numpy as np
from loopty import Arr, Fin, Schedule, dims, kernel
from loopty.schedule.guards import All, Divisible, RangeBound

(N,) = dims("N")

@kernel
def scale(x: Arr[Fin[N], np.float32], a: np.float32, y: Arr[Fin[N], np.float32]):
    for i in y.dom:
        y[i] = a * x[i]

# Checked fast path for aligned large inputs; verified general fallback for all shapes.
dispatch = Schedule(scale, target="c").specialize_when(
    All(Divisible("N", 16), RangeBound("N", lo=64)),
    transform=lambda s: s.vectorize(scale.i, width=16),
    fallback_transform=lambda s: s.vectorize(scale.i, width=4),
    label="aligned_vec16",
)
```

Every branch starts from the same `@kernel` specification and discharges its
own schedule legality checks. For dynamic trip counts that need zero-waste tail
stripping inside one kernel, pair this with `Schedule.tile_waterfall`.

---

## 7. Calibrate real hardware and model the whole solver first

> *Measure the hardware; do not guess from presets. Model the whole solver before tuning one loop.*

A 3× speedup on a kernel that takes 5% of total solver time saves 3.3% wall
time. Likewise, tuning against a datasheet peak bandwidth that your real host
never sustains sends you chasing the wrong bottleneck.

**Don't:**

```python
# Guessing tile sizes blindly against a generic preset on one isolated kernel,
# ignoring launch overhead and the stage that actually dominates wall time.
sched = Schedule(stage_b, target="c").tile(stage_b.i, stage_b.j, 32, 32)
```

**Do (The Loopty Way):**

Calibrate your actual machine once (fast, cached by neutral hardware
fingerprint):

```sh
loopty calibrate --target c --suite full --save hw.json
```

Then model the entire multi-stage solver against the calibrated profile before
tuning a single loop:

```python
from loopty.perf.profiler import calibrate_device
from loopty.perf.roofline import SolverStage, analyze_solver_roofline

dev = calibrate_device("c")  # Reads cached calibration or measures live (< 1 s)

report = analyze_solver_roofline(
    [
        SolverStage("near_field", sched_p2p, shapes={"N": 65536}, n_launches=1),
        SolverStage("m2l_translate", sched_m2l, shapes={"N": 65536}, n_launches=4),
        SolverStage("far_eval", sched_l2p, shapes={"N": 65536}, n_launches=1),
    ],
    target="c",
    profile=dev,
)
print(report.summary())  # Amdahl stage shares, pipe gaps, launch overhead, ceiling
```

Now you know *which* stage caps end-to-end throughput and *why* (DRAM ceiling,
ISA pipe gap, or launch latency). Tune the dominant stage first; verify real
speedups with `sched.profile(inputs, device_profile=dev)`. See
[Roofline, profiler & contracts](roofline.md).

---

## 8. Respect the oracle, TCB gates, and performance contracts

> *When the oracle says no, listen — never route around it. Check the contracts before you celebrate the timing. If you need hand-written C glue, the compiler is missing a primitive.*

A refused cast, a `Status.REFUTED` obligation, or an
`UnsupportedTemplateLowering` exception is not a nuisance to silence — it is
the compiler showing you a concrete bug before it ships. And once a schedule is
fast, pin its structural invariants as CI contracts so a later refactor cannot
silently regress coalescing, vector width, or register spills.

**Don't:**

```python
# Swallowing IllegalCast, skipping decided_facts(...), or dropping
# into raw C intrinsics without checking whether the kernel has a Where[...]
# mask or ragged domain that the fast template would silently ignore.
```

**Do (The Loopty Way):**

```python
from lanky.ledger import Status
from loopty import Schedule, decided_facts
from loopty.verify.contracts import (
    assert_max_barriers,
    assert_tiled,
    assert_zero_spills,
)
from loopty.verify.tcb_gate import verify_template_domain_contract

# 1. Verify kernel obligations statically (0 REFUTED) before scheduling.
facts = decided_facts(gemm.term)
refuted = [f for f in facts if f.status is Status.REFUTED]
assert not refuted, refuted

# 2. Gate any specialized ISA template with default-deny exact ISL matching.
cert = verify_template_domain_contract(
    gemm,
    template_name="dense_gemm_template",
    supported_masks=("dense",),
)
assert cert.verified

# 3. Pin structural performance invariants in offline CI unit tests.
sched = Schedule(gemm, target="c").tile(gemm.m, gemm.n, 16, 16)
sched.enforce_contracts(
    [
        assert_tiled(gemm.m, min_factor=16),
        assert_zero_spills(max_private_bytes=256),
        assert_max_barriers(max_dynamic_barriers=2),
    ]
)
```

### Search proposes, the checker accepts

> *Search may propose anything; only the checker accepts.*

Search, tuning and advice need no proof, because nothing they say is believed.
A cost model, a move list, an evolution, an e-graph rule or a measured time can
only propose a move. Every move then passes the same checks as one you wrote by
hand. So a bad heuristic can make a kernel slower. It cannot make it wrong.

When you write search code:

- Build candidates with `Schedule` calls, and let a refusal drop the candidate.
  Never turn a refusal into "use it anyway".
- Compare kernels by their terms or by a proof. Agreement on sample inputs is a
  test: it may reject a candidate, and it may not accept one on its own.
- Do not prove the search. Prove the step it takes.
- Add the new entry point to `tests/soundness/test_hostile_proposers.py`, which
  feeds each search wrong and random proposals and checks what comes out.

Four things stay with you. The proofs are about real numbers, so a proved
rewrite can still round differently. A tuner that builds its own kernels takes
the kernel from your builder; pass `baseline_schedule=` to `autotune` to have
them compared. Rules of your own in `synthesize_safe_lir_kernel(extra_rules=...)`
are only tested, on sample points. And an explicit opt-out, such as
`verify_equivalence=False` or `verify_parity=True`, is yours to answer for.

When a genuinely new hardware pattern or lowering cannot be expressed through
existing `Schedule`, `loopty.aot`, or `LayoutTransform` primitives, **do not
paper over it with raw C glue**. Add the missing checked primitive — with its
ISL obligations and TCB gate — so every kernel in the codebase inherits it.

---

## 9. Specify in `Real`; refine precision in the schedule with a proof

> *Specify in Real; lower precision with a proof.*

Hardcoding `np.float32(...)` casts and fixed storage dtypes inside `@kernel`
bodies binds mathematical formulas to one machine format and makes it easy to
silently drop precision into `fp16` overflow or narrow-accumulator drift.

**Don't:**

```python
import numpy as np
from loopty import Arr, Fin, dims, kernel, reduce_sum

nt, k, m = dims("nt k m")

# Hardcoded float32 casts inside @kernel lock out fp64 oracles and checked fp16 lowering.
@kernel
def linear_hardcoded(
    x: Arr[Fin[nt], Fin[k], np.float32],
    w: Arr[Fin[m], Fin[k], np.float32],
    b: Arr[Fin[m], np.float32],
    out: Arr[Fin[nt], Fin[m], np.float32],
):
    for p, o in out.dom:
        out[p, o] = b[o] + reduce_sum(x[p, j] * w[o, j] for j in w.dom[o])
```

**Do (The Loopty Way):**

Write the kernel over `Real` (or `T = DType("T", default=Real, kind="floating")`,
as every kernel in `loopty.stdlib.ml` does) with plain mathematical literals
(`0.5`, `1.0`), then lower precision through checked `Schedule.precision(...)`:

```python
from loopty import Arr, DType, Fin, Real, Schedule, dims, kernel, reduce_sum
from loopty.stdlib import ml

# Polymorphic over Real: runs natively on float64, float32, or float16 NumPy arrays
# and lowers to any precision with formal dynamic-range & error-bound checks.
sched_fp16 = Schedule(ml.linear, target="c").precision(
    "fp16",
    accum="fp32",
    bounds={"x": (-4.0, 4.0), "w": (-1.0, 1.0), "b": (-0.5, 0.5)},
    tol=1e-2,
    reduction_len=128,
)
print(sched_fp16.precision_report().summary())

# Or let Loopty choose the narrowest provably safe precision for a tolerance:
sched_auto = Schedule(ml.linear, target="c").precision(
    "auto", tol=1e-5, bounds=(-10.0, 10.0), reduction_len=128
)
```

Unsafe drops — such as `fp16` when value bounds can exceed `65504`, or `fp16`
accumulation over long reductions `K` where `K * eps_fp16` exceeds `tol` — are
**refused** with `PrecisionBudgetError` and an actionable recommendation
(`accum="fp32"`, `per_block_scale=True`, or promoting to `fp32`).

---

## 10. Author at the mathematically natural kernel boundary (and use `@loopty.foreign` for external FFI)

> *Cut kernels at the math, never at the plumbing. Bind external libraries with a contract; never hand-roll ctypes glue.*

A `@kernel` boundary should match a **mathematically natural operator** (one
coherent PDE, linear-algebra, or quadrature stage), not an
**engineering-imposed boundary** created by target differences, tail cleanup,
or micro-kernel splintering. Cloning kernels into `_cpu`/`_gpu`/`_tiled`/
`_tail`/`_fp16`/`_batch`/`_even`/`_odd`/`_box_scale` copies, shattering one
operator into 8–15 LOC `zero`/`copy`/`pack`/`unpack` micro-kernels driven by
Python loops, or wrapping BLAS/LAPACK in `ctypes.CDLL` + `ThreadPoolExecutor`
turns clean math into uncheckable glue.

**Don't:**

```python
# Engineering-imposed fragmentation: cloning one operator for targets/tails,
# shattering it into tiny zero/pack/unpack splinter kernels driven from Python,
# and hand-rolling ctypes.CDLL("libopenblas.so") + ThreadPoolExecutor around
# external BLAS with unchecked pointer casts and manual C/F stride assumptions:
# zero_buf(tmp) -> pack_tiles(x, tmp) -> op_cpu_tiled_even(tmp, y) -> unpack_tail(y)
```

**Do (The Loopty Way):**

Write **one** mathematical `@kernel` and push tiling, vectorization, batching,
precision, symmetry, OpenMP, and CPU/GPU targeting into `Schedule`. Compose
sequential stages inside a single compiled `.so` via multi-stage `@kernel` /
`LIRSchedule` / `LIRKernelCall`. When calling external C or Fortran libraries
(`dgemm_`, LAPACK, external `.so`, or `AOTExternalCModule`), declare a typed
`@loopty.foreign` contract (`LIRForeignCall`):

```python
import loopty
from loopty import Arr, Fin, Real, Schedule, dims, kernel

B, m, k, n = dims("B m k n")

@loopty.foreign(
    symbol="dgemm_",
    library="openblas",
    abi="fortran",
    reads=("a", "b"),
    in_out=("c",),
    thread_safe=True,
)
def dgemm(
    transa: str,
    transb: str,
    m_: "i32",
    n_: "i32",
    k_: "i32",
    alpha: Real,
    a: Arr[Fin[m], Fin[k], Real, "F"],
    lda: "i32",
    b: Arr[Fin[k], Fin[n], Real, "F"],
    ldb: "i32",
    beta: Real,
    c: Arr[Fin[m], Fin[n], Real, "F"],
    ldc: "i32",
) -> None: ...

# Compose batch orchestration and typed FFI into one compiled .so (no ctypes / ThreadPoolExecutor):
@kernel(non_polyhedral=True)
def batched_dgemm(
    A: Arr[Fin[B], Fin[m], Fin[k], Real],
    W: Arr[Fin[B], Fin[k], Fin[n], Real],
    C: Arr[Fin[B], Fin[m], Fin[n], Real],
):
    for b in Fin[B]:
        dgemm("N", "N", m, n, k, 1.0, A[b], m, W[b], k, 0.0, C[b], m)

sched_ffi = Schedule(batched_dgemm).parallelize_disjoint("b")
c_source = sched_ffi.emit_c(openmp=True)
```

`@loopty.foreign` checks buffer shapes, symbolic dimensions, C/Fortran
contiguity, and aliasing in compiled C99 entry checks, unlocks OpenMP
parallelization (`thread_safe=True`) and loop-invariant hoisting (`pure=True`)
in `LIRSchedule`, and records honest `"external-ffi-unverified"` provenance.
And if Loopty ever forces you to splinter or clone a natural mathematical
kernel because of a missing compiler primitive, treat it as an upstream DevEx
defect rather than normalizing the workaround downstream.

---

## Where to go next

- **Mathematical derivations (verbs, pipeable rules, Clifford):** [Mathematical derivations (`loopty.derive`)](derive.md)
- **9-package architecture & boundaries:** [Where a change belongs](layers.md)
- **Coding agent & developer playbook:** [skills/idiomatic-loopty/SKILL.md](../skills/idiomatic-loopty/SKILL.md)
- **30-second mental model & gotchas table:** [Loopty Cheat Sheet](cheatsheet.md)
- **One-page syntax cheat sheet:** [Canonical recipes](idioms.md)
- **GPU mapping & offline cost model:** [Coming from CUDA, OpenCL, or Loopy](for-gpu-experts.md)
- **Whole-pipeline lowering & quantization:** [Pipelines & quantization](pipelines-and-quantization.md)
- **Roofline, calibration & CI contracts:** [Roofline, profiler & contracts](roofline.md)
- **End-to-end zero-glue case study:** [Step 7: Transformer classifier in Wasm](step-7.md)
