# Pipelines, fusion, layouts, quantization & budget planning

Beyond single-kernel schedules, Loopty provides checked whole-pipeline lowering,
kernel fusion, bijective layout repacking (including sub-byte `UInt4`/`Int4`),
mixed-precision block quantization, waterfall tiling, and declarative
hardware-budget planning.

## Whole-pipeline arena lowering & ISL demand slicing

`loopty.pipeline` lowers multi-stage `@program` or explicit `Pipeline` graphs
into a single arena-allocated C or WebAssembly translation unit with zero
per-stage heap allocations:

- **Auto-inferred internal buffers & graph-colored arena (`ArenaPlan`):**
  Automatically infers intermediate buffers wired between stages (with optional
  `buffers=` overrides via `BufferSpec` for custom alignment or zero-init),
  computes exact stage liveness intervals, assigns non-overlapping byte offsets
  with configurable alignment, and proves disjointness via
  `plan.verify_disjoint()`. The intervals come from the cells that the stages
  read and write. A buffer that starts as zeros is in use from the start if a
  stage may read one of the zeros. A buffer that a round of a `LoopStage` reads
  as an earlier round left it is in use for the whole loop. Where isl cannot tell
  that a read finds something written, a buffer without zeros shares with no other.
- **Index arrays:** A buffer whose elements are `Fin[m]` holds `int32` on every
  target, also if `inputs=` or `buffers=` names another integer type. An array you
  pass in another type is converted, and a value that `int32` does not hold is
  refused. A compiled pipeline does not check that an index is below `m`.
- **ISL demand slicing (`Pipeline.prune_dead_slices`):** Given a requested
  output slice (for example, the last token of a sequence or a subset of output
  channels), propagates demand backward through every stage's ISL access
  relations to eliminate dead producer work, returning a verified `SliceReport`.

```python
from loopty import Pipeline, compile_pipeline, emit_pipeline_c, pipeline_from_program

pipe = pipeline_from_program(my_program, name="forward")
arena = pipe.arena_plan(sizes={"seq": 64, "d": 256})
assert arena.verify_disjoint()
print(f"Arena savings: {arena.savings_bytes} bytes ({arena.savings_ratio:.1%})")

c_src = emit_pipeline_c(pipe, target="c", sizes={"seq": 64, "d": 256})
compiled = compile_pipeline(pipe, target="c", sizes={"seq": 64, "d": 256})
```

### A buffer has one shape

Two stages that share a buffer have to declare the same shape for it. loopty compares
the shapes for all sizes when you make the pipeline:

```python
import numpy as np
import pytest

from loopty import Arr, Fin, Pipeline, dims, kernel

n, m = dims("n m")


@kernel
def every_fourth(x: Arr[Fin[n], np.float64], t: Arr[Fin[(n + 3) // 4], np.float64]):
    for i in t.dom:
        t[i] = x[4 * i]


@kernel
def twice(t: Arr[Fin[n], np.float64], y: Arr[Fin[n], np.float64]):
    for i in y.dom:
        y[i] = 2 * t[i]


with pytest.raises(ValueError, match="1 and 2 at n = 2. They agree only for n = 0 and 1"):
    Pipeline("two", [every_fourth, twice], inputs=["x"], outputs=["y"])
```

Give the second stage a length of its own, and it takes the one of the buffer:

```python
@kernel
def twice(t: Arr[Fin[m], np.float64], y: Arr[Fin[m], np.float64]):
    for i in y.dom:
        y[i] = 2 * t[i]


pipe = Pipeline("two", [every_fourth, twice], inputs=["x"], outputs=["y"])
assert str(pipe.buffer_specs["y"].shape[0]) == "(n + 3) // 4"
```

A stage that declares `t` with `(m + 3) // 4` where the buffer has `(n + 3) // 4` means
one size by both names, so its `m` is `n`.

For asynchronous GPU TMA pipelines (`Step`, `Buffer`, `Protocol`, `check`,
`require`), `loopty.pipeline` also provides the happens-before race-freedom
checker documented in [CUDA](cuda.md#what-is-not-checked-yet).

### `size_hints` plan memory

`size_hints={"n": 1024}` and `sizes=` say which sizes you expect, so that the buffers
get their places before the first call. They never decide what is computed. The arrays
of a call do:

```python
import numpy as np

from loopty import Arr, Fin, Pipeline, compile_pipeline, dims, kernel

(n,) = dims("n")


@kernel
def twice(x: Arr[Fin[n], np.float64], t: Arr[Fin[n], np.float64]):
    for i in t.dom:
        t[i] = 2 * x[i]


@kernel
def plus_one(t: Arr[Fin[n], np.float64], y: Arr[Fin[n], np.float64]):
    for i in y.dom:
        y[i] = t[i] + 1


pipe = Pipeline(
    "two", [twice, plus_one], inputs=["x"], outputs=["y"], size_hints={"n": 3}
)
run = compile_pipeline(pipe)
y = np.zeros(6)
run(x=np.arange(6.0), y=y)
assert y.tolist() == [1, 3, 5, 7, 9, 11]
```

- **C:** arrays that need more memory than was planned make loopty build the pipeline
  once more, for any size. The C source by itself stops there with a trap.
- **WebAssembly:** a module has the memory it was compiled with. Larger arrays are
  refused, and the message has the `size_hints` to compile with.
- **Arrays that disagree** are refused wherever loopty makes the call: `two: y has
  length 4 along axis 0, declared as n, but x gives n = 6.`
- **An emitted CUDA driver** cannot check this. It takes pointers and the sizes, so
  whoever calls it has to give arrays of these sizes. Two names that the pipeline takes
  for one size are one parameter there.

## Checked kernel fusion

`loopty.fusion` fuses producer–consumer `@kernel` pairs (`fuse_kernels`) or
chains (`fuse_chain`) into a single `@kernel`, contracting the intermediate
buffer and checking dataflow legality with ISL before emitting the fused body:

```python
from loopty import fuse_chain, fuse_kernels

fused = fuse_kernels(producer, consumer, buffer="tmp", name="fused_stage")
chain = fuse_chain([stage_a, stage_b, stage_c], buffers=["t1", "t2"])
```

The fused kernel has to run what the two kernels ran, one after the other. Where
that is not possible, `fuse_kernels` raises `FusionError` and names the two
instances that would change places. `contract_intermediate=False` keeps the buffer
inside the fused kernel, and then the producer runs first.

## Bijective layout repacking & sub-byte types

`loopty.layout` pairs offline weight packing with ISL-proved bijective index
remapping (`LayoutTransform`):

- **Sub-byte storage types (`UInt4`, `Int4`):** Pack two 4-bit integers per
  byte with explicit range bounds (`Fin` / value-range obligations) and
  bit-exact `pack` / `unpack` helpers.
- **Concrete packed layouts:**
  - `RowBlockLayout`: Contiguous `k`-row packed tiles (`[m // R, k, R]`) for
    register-resident multi-row GEMV/GEMM accumulators.
  - `TilePackLayout`: 2D cache- and SIMD-friendly tile packing.
  - `QuantBlockLayout`: Block-quantized weight layout pairing packed integer
    blocks with per-block scale factors.

Every `LayoutTransform` carries an ISL bijection proof (`transform.facts`,
`transform.isl_proved`) guaranteeing every logical element maps to a unique
physical address.

## Mixed-precision block quantization (`Q8_0`, `Q4_0`, `W7A8`)

`Schedule.quantize` (or `quantize_kernel` / `quantize_layer_map`) lowers a
floating-point linear/GEMM weight parameter into a verified quantized kernel:

| Scheme | Weights | Activations | Key property |
| --- | --- | --- | --- |
| `Q8_0` | 8-bit signed per-block | Dynamic `Q8_0` | Portable SIMD128 / AVX2 / NEON integer dot |
| `Q4_0` | 4-bit packed (`UInt4`) | Dynamic `Q8_0` | 2× memory compression + zero-point correction |
| `W7A8` | 7-bit unsigned (`[0, 127]`) per-row | Dynamic `Q8_0` | Zero-hsum Relaxed-SIMD (`0x113`) path with no per-block activation sum |

```python
qsched = Schedule(linear, target="wasm").quantize("W", scheme="W7A8")
packed_w = qsched.pack_weights(w_fp32)
q_act = qsched.quantize_activations(x_fp32)
wasm_mod = qsched.compile_wasm(relaxed_simd=True)
```

Every `QuantizedSchedule` bundles:

- Offline weight packing (`pack_weights`) and dynamic activation quantization
  (`quantize_activations_q8`),
- ISL-verified 4-row packed indexing (`0 REFUTED`),
- `dot_isa` non-overflow proofs (`check_dot_obligations`), and
- A `DECIDED` quantization error-bound ledger fact.

## Greedy ISL-proved waterfall tiling

`Schedule.tile_waterfall` (or `tile_waterfall`) decomposes a dynamic loop of
arbitrary trip count `T >= 0` into disjoint, exhaustive greedy strips (for
example widths `(8, 4, 1)`), eliminating tail padding waste while hoisting
invariant loads across strips:

```python
wf = Schedule(matmul, target="wasm").tile_waterfall(matmul.m, widths=(8, 4, 1), hoist="W")
print(wf.facts)  # ISL partition & coverage proofs
```

## Hardware-budget advisor & composable blocks

- **`loopty.blocks`:** High-level `@kernel` / `Pipeline` builders for common
  neural-network stages (`linear_block`, `residual_norm_block`, `mlp_block`,
  `attention_block`, and full multi-layer `encoder_stack`) that lower through
  ordinary checked Loopty IR.
- **`loopty.budget.fit_budget` / `Pipeline.fit_budget`:** Combines exact
  `ArenaPlan` memory footprints with roofline latency models to select
  per-layer precision assignments (`BudgetPlan`) meeting caller-specified
  `max_ms` and `max_mem_mb` constraints (such as Cloudflare Workers' 10 ms CPU
  and 128 MB memory limits).

```python
from loopty.pipeline.blocks import encoder_stack
from loopty.perf.budget import fit_budget

pipe = encoder_stack("encoder", n_layers=6, d_model=384, d_ff=1536, seq_len=64)
plan = fit_budget(pipe, max_ms=10.0, max_mem_mb=64.0, device="wasm_relaxed_simd")
print(plan.summary())
```

## Widening dot-product ISA lowering & shared `fast_math`

- **`loopty.dot_isa`:** Detects integer widening dot reductions directly from
  Loopty IR (`detect_widening_dots`), proves intermediate accumulator bounds
  cannot overflow (`check_dot_obligations` via `lanky`), and lowers to native
  ISA helpers (`emit_isa_dot_helper`, `lower_widening_dot`) across
  `"wasm_simd128"`, `"wasm_relaxed_simd"`, `"x86_avx2"`, `"x86_avx_vnni"`,
  `"x86_avx512_vnni"`, `"arm_neon"`, and `"cuda_dp4a"`.
- **`loopty.fast_math`:** Derives an immutable `MathPolicy` from a kernel or
  schedule's exactness level (`"exact"`, `"reassoc"`, `"approx"`), generates
  `-INFINITY`/`NaN`-preserving compiler flags (`c_compiler_flags`, keeping
  `reduce_max` and online softmax sound), emits freestanding vectorizable math
  helpers on demand (`freestanding_math_preamble`), and records transparent
  ULP-bound ledger facts (`fast_math_facts`).

See [WebAssembly & SIMD128](wasm.md) for live edge benchmarks built from these
primitives and [Roofline, profiler & contracts](roofline.md) for static and
empirical performance verification.
