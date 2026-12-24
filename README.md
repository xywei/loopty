# Loopty

[Documentation](https://xywei.github.io/loopty/) · [The Zen of Loopty](docs/zen.md) · [Mathematical derivations](docs/derive.md) · [Agent skill](skills/idiomatic-loopty/SKILL.md) · [For GPU experts](docs/for-gpu-experts.md) · [Verified migration](docs/migrate.md) · [Canonical recipes](docs/idioms.md) · [Loopty ❤️ Loopy](https://xywei.github.io/loopty/loopy.html) · [Elements](https://xywei.github.io/loopty/elements.html) · [Schedule inspector](https://xywei.github.io/loopty/inspect.html) · [Coming from Loopy or Triton](https://xywei.github.io/loopty/coming-from.html)

**Pythonic HPC**

> **Using Loopty with a coding agent?** Install the bundled [`idiomatic-loopty`](skills/idiomatic-loopty/SKILL.md) skill with `loopty install-skill --global` (or `npx skills add xywei/loopty`), or read it anytime via `loopty skill` / `loopty.skill_path()`.

> [!NOTE]
> **Experimental & actively evolving (pre-1.0).** Loopty is early research software — APIs, syntax, and internals are unstable and anything may change as we sharpen the compiler on real workloads.
>
> **What already works today:** formal polyhedral/ISL schedule checking across C, OpenCL, CUDA, and freestanding WebAssembly Relaxed SIMD — already powering FlashAttention kernels on GPUs and AVX-512 CPUs, billion-DOF 3D Fast Multipole volume-potential solvers, and a zero-glue 22.7M-parameter FinBERT classifier running in `6–9 ms` (`13.7 KiB` gz Wasm) on Cloudflare’s Free Plan ([Step 7](https://xywei.github.io/loopty/step-7.html)).
>
> **Where it is headed:** a single checked compiler layer spanning scientific PDEs, GPU tensor cores, mixed precision, out-of-core streaming, roofline-guided specialization, and portable hardware calibration.
>
> **Feedback is very welcome** — if you have criticisms, rough edges, design ideas, or workloads you want to throw at it, please open an [issue](https://github.com/xywei/loopty/issues) or start a [discussion](https://github.com/xywei/loopty/discussions).

[Run your first kernel](https://xywei.github.io/loopty/quickstart.html) · [Steps](https://xywei.github.io/loopty/steps.html) · [Step 7: Wasm Transformer](https://xywei.github.io/loopty/step-7.html) · [Explore an MPI deadlock](https://xywei.github.io/loopty/progress.html)

Write numerical kernels in typed Python. Derive faster and numerically safer algorithms that say what was checked of them, compose hardware schedules, and check every transformation against the mathematical specification.

```text
Textbook @kernel  ──▶  derive() (9 math verbs + evidence)  ──▶  Schedule / Pipeline (ISL + hardware)  ──▶  Compiled
```

| | Mathematical specification | Mathematical derivation ([`loopty.derive`](docs/derive.md)) | Checked execution & memory plan |
| :--- | :--- | :--- | :--- |
| **Single kernel** | `@kernel` (index-space math; runs on NumPy) | `derive(knl)` — 9 orthogonal verbs & pipeable `rules` across 3 soundness tiers (`EXACT`, `ACCURACY_RESCUE`, `BOUNDED_APPROX`), plus `dim_generic` & `clifford` | `Schedule` — tiling, `ring_buffer`, fusion, vectorization, precision/quantization, `compile_c`, OpenCL/CUDA/Wasm |
| **Multi-kernel** | `@program` (multi-kernel call graph) | Compose derived kernels with `.explain()` / `.audit()`, which say what is proved, tested or assumed | `Pipeline` — liveness-colored arena, ISL demand slicing, single zero-glue C/OpenCL/CUDA/Wasm binary |

### The 3-Layer Zen in Action

Start from a textbook `@kernel`, derive a faster/safer formulation via `loopty.derive` (e.g., Goertzel–Clenshaw recurrence elimination, Shewchuk exact geometric predicates, Ozaki INT8 slices with an error bound, or compile-time blade-pruned Clifford algebra `Cl(p, q, r)`), then lower straight to hardware with `Schedule.ring_buffer` and `Schedule.compile_c()`:

```python
from loopty import derive
from loopty.derive import FourierCosSin, rules

# Eliminate cos(m*phi)/sin(m*phi) via Goertzel-Clenshaw (EXACT), then compact
# recurrence history into two scalar shift registers, 0 REFUTED:
d = (
    derive(azimuthal_t2e)
    .evaluate("out", axis="m", method="clenshaw", family=FourierCosSin)
)
d.audit()  # refuses a refuted fact; d.explain() says what is tested or assumed

fn = (
    d.schedule(target="c")
    .ring_buffer("u", "t", mode="registers")
    .ring_buffer("v", "t", mode="registers")
    .compile_c()  # zero-copy native host C shared library
)

# Composable pipeable recipes work the same way:
recipe = rules.clenshaw("out", axis="m", family=FourierCosSin) | rules.compensated_sum("out")
```

Read the full 9-verb & 3-soundness-tier guide in [Mathematical Derivations (`loopty.derive`)](docs/derive.md).

Run a kernel on NumPy or compile it with Loopy for C, OpenCL, CUDA, or [standalone WebAssembly + SIMD128](docs/wasm.md). If a transformation would make a read run before its write, the diagnostic identifies the two iterations involved.

[Execution plans](docs/execution.md) connect compiled kernels, transfers and library calls. The [synchronization checker](docs/effects.md) identifies missing handoffs between them.

New to parallel computing? [Move six numbers](https://xywei.github.io/loopty/first.html) and [coordinate two workers](https://xywei.github.io/loopty/causality.html) directly in the browser.

[CUDA and OpenCL reference](https://xywei.github.io/loopty/gpu.html) · [Three graph views](https://xywei.github.io/loopty/graphs.html) · [Transformation contracts](https://xywei.github.io/loopty/contracts.html)

## Coming from CUDA / OpenCL / Loopy?

`@kernel` is the **math spec** (an index-space comprehension, not sequential execution order); `Schedule` is your **CUDA / OpenCL control panel**. Every schedule transformation is checked by `isl` before codegen, and you can inspect the exact generated OpenCL C, `__local` memory, barrier placement, coalescing, and occupancy offline — no GPU required.

**1. Write the math once (also runs natively on NumPy as your reference oracle):**

```python
import numpy as np
from loopty import Arr, Schedule, dims, emit_code, kernel, reduce_sum
from loopty.perf.tools import analyze_schedule
from loopty.stdlib.transforms import tile_2d_local

M, K, N = dims("M K N")

@kernel
def gemm(A: Arr[M, K, np.float32], B: Arr[K, N, np.float32], C: Arr[M, N, np.float32]):
    for m, n in C.dom:
        C[m, n] = reduce_sum(A[m, k] * B[k, n] for k in A.dom[m])
```

**2. Schedule it for a GPU — one recipe call or explicit low-level steps:**

```python
sched = tile_2d_local(
    Schedule(gemm, target="opencl"),
    row=gemm.m, col=gemm.n, reduce=gemm.C.k,
    a=gemm.A, b=gemm.B,
    tile_m=16, tile_n=16, tile_k=16, pad=1,
)
```

<details>
<summary>Zero black-box magic: the explicit Schedule steps tile_2d_local expands to (emits identical C)</summary>

```python
explicit = (
    Schedule(gemm, target="opencl")
    .split(gemm.C.k, 16)
    .running(gemm.C.k.outer, keep="acc")
    .tile(gemm.m, gemm.n, 16, 16)
    .interchange(gemm.C.k.outer, gemm.m.inner)
    .cache_local(gemm.A, at=gemm.C.k.outer, name="A_loc", pad=(0, 1))
    .cache_local(gemm.B, at=gemm.C.k.outer, name="B_loc", pad=(0, 1))
)
explicit = (
    explicit.contract(explicit.acc, memory="private")
    .tag({
        gemm.n.outer: "g.0", gemm.m.outer: "g.1",
        gemm.n.inner: "l.0", gemm.m.inner: "l.1",
        explicit.A_loc.m: "l.1", explicit.A_loc.k: "l.0",
        explicit.B_loc.k: "l.1", explicit.B_loc.n: "l.0",
    })
)
assert emit_code(sched) == emit_code(explicit)
```

For an explicit accumulation loop (`for k in A.dom[m]: C[m, n] += ...`), you can also chain `.unroll(k.inner)` to fully unroll the inner tile loop.

</details>

**3. Inspect the generated OpenCL C and static GPU cost model directly:**

Verbatim excerpt from `emit_code(sched)` (identical to `loopy.generate_code_v2(sched.kernel).device_code()`; signed index math is wrapped in `as_int(convert_uint(...))` to prevent overflow UB):

```c
#define lid(N) ((int) get_local_id(N))
#define gid(N) ((int) get_group_id(N))

__kernel void __attribute__ ((reqd_work_group_size(16, 16, 1))) gemm(int const K, int const M, int const N, __global float const *__restrict__ A, __global float const *__restrict__ B, __global float *__restrict__ C)
{
  __local float A_loc_window[272];
  __local float B_loc_window[272];
  float acc_k;
  float acc_window[1];
  ...
  for (int t = 0; t <= ...; ++t)
  {
    barrier(CLK_LOCAL_MEM_FENCE) /* for A_loc_window (A_loc_fill rev-depends on acc_step_k_update) */;
    /* coalesced cooperative loads into 16x17 bank-conflict-padded __local tiles (272 floats each) */
    ...
    acc_k = 0.0f;
    barrier(CLK_LOCAL_MEM_FENCE) /* for A_loc_window (acc_step_k_update depends on A_loc_fill) */;
    ...
      acc_window[0] = acc_window[0] + acc_k;
    ...
  }
}
```

Verbatim `print(analyze_schedule(sched, device="generic_gpu"))` output:

```text
CostModelReport(gemm, target=opencl, device=generic_gpu)
  Work-group size: 256 | Occupancy: 100.0% (8 WGs/SM) | Score: 78.1
  Memory: __local=2176 B, __private=8 B, est_regs=25/item, barriers=2
  Global coalescing: reads=2 coalesced / 0 strided, writes=2 coalesced / 0 strided
  Diagnostics (1):
    - [MEDIUM] EXCESSIVE_BARRIERS: High barrier overhead (2 total, 2 inside sequential loops) — Found 2 work-group barrier(s) with 2 inside sequential loop nest(s). Suggestion: Fuse consecutive local-memory stages, increase work per barrier via tiling/coarsening, or avoid unnecessary loop-carried __local synchronization.
```

| CUDA / OpenCL | Loopty `Schedule` / `loopty.perf.tools` |
| --- | --- |
| `blockIdx` / `threadIdx` (`get_group_id` / `get_local_id`) | `.on_groups(loop, axis=...)` / `.on_items(loop, axis=...)` (or `.parallel_for(..., device="auto")`) |
| `__shared__` + `__syncthreads()` (`__local` + `barrier`) | `.cache_local(k.A, at=..., pad=(0, 1))` or `tile_2d_local(...)` (barriers verified statically) |
| Bank-conflict padding (`[16][17]`) | `pad=1` or `pad=(0, 1)` on `.cache_local` / `tile_2d_local` |
| `#pragma unroll` | `.unroll(loop)` or `.unroll(loop, factor=4)` |
| Vectorization (`vec` / SIMD) | `.vectorize(loop, width=4)` (`"vec"` on OpenCL, `#pragma omp simd` on C) |
| Per-thread registers & register blocking | `.contract(acc, memory="private")` + `.ring_buffer(..., mode="registers")` + `.unroll` |
| Split-K & async H2D double buffering | `.split_reduce(..., parts=4)` + `stream_batches(..., slots=2, pinned=True)` |
| Static occupancy & coalescing gates | `analyze_schedule(sched, device="generic_gpu")` / `assert_perf_budget(...)` |
| Inspect device code & barriers | `loopty.perf.tools.inspect(sched)` / `loopty.emit_code(sched)` |
| Drop-in Loopy / PyOpenCL interop | `sched.kernel` (`loopy.TranslationUnit`) / `sched.launch(queue, ...)` |

Adopt one kernel at a time in an existing PyOpenCL or Loopy codebase (zero framework rewrite), or trace NumPy-style expressions into a verified Loopty program with [`loopty.ir.xp`](docs/array-expressions.md) when you prefer array syntax over explicit loops. Read the full hardware-control cookbook in [Coming from CUDA, OpenCL, or Loopy](docs/for-gpu-experts.md).

## 9-Package Architecture

`src/loopty/` is organized into **9 clean, acyclic packages** (enforced by `tests/test_package_boundary.py`, with a lazy `< 50 ms` root `import loopty`):

```text
src/loopty/
├── __init__.py       # Minimal lazy public API (0 eager heavy imports)
├── cli.py / math.py  # CLI (check, run, calibrate, cache, skill) & kernel math
├── ir/               # Language, types, domains, Term IR, tracing, dim_generic, xp
├── verify/           # ISL bridge, oracle, obligations, precision, roundoff, proof/TCB gates, contracts
├── backends/         # Lowering, compiled, disk/build caches, native_c, SIMD, CUDA, OpenCL, Wasm
├── schedule/         # Schedule transforms, ring_buffer, pack, batch, guards, fusion, quantize
├── derive/           # 9-verb mathematical derivations (Waves A–F + clifford + rules)
├── pipeline/         # Multi-kernel programs, blocks, arenas, slicing, launches, out-of-core
├── perf/             # Roofline, cost model, calibration, autotile, autotune, evolve, tools/
├── migrate/          # C / Python / Julia / Loopy lifters
└── stdlib/           # Reusable standard library kernels, devices, identities, recipes
```

## Computations and schedules

A kernel defines what to compute. A schedule specifies how to run it.
For example, the same transpose can traverse rows, traverse columns or
work in tiles. Each schedule retains its history and the checks for its steps.

A recipe is a Python function that takes a schedule and returns another one.
You can [compose recipes](docs/composing.md), generate variants and
[compare their iteration orders](docs/laws.md) over symbolic domains.
The [interactive table](https://xywei.github.io/loopty/elements.html)
groups operations by purpose and links each one to its implementation.

Reusable recipes live in `loopty.stdlib`. Benchmarking, device-keyed
autotuning, code/occupancy inspection, parity verification, and launch tracing
live in `loopty.perf.tools` (`inspect`, `check_against_native`, `bench`,
`compare_schedules`, `tune`, `trace_launches`), strictly above the
[core packages](docs/layers.md).

For the philosophy and "Don't / Do" patterns behind idiomatic Loopty code (for
both humans and coding agents), read [The Zen of Loopty](docs/zen.md) and the
accompanying [`idiomatic-loopty` skill](skills/idiomatic-loopty/SKILL.md). For
a one-page cheat sheet of modern v0.10+ patterns (`dims`, `Arr[n, m, T]`,
`DType`/`Const`, count-free `Ragged("fam")`, `scratch()`, `parallel_for(...,
device="auto")`, and `Schedule.launch(..., checking_once=...)`), see
[Canonical Loopty Recipes](docs/idioms.md).

Use the [compilation guide](docs/compilation.md) to inspect how a kernel or
program maps to device launches.

See [memory spaces and layouts](docs/hardware.md) for an OpenCL scratchpad
and a transfer adapter for a custom device.

## Install

For use in your own project, install `loopty` in a Python 3.12 or 3.13
environment. Running compiled C kernels also requires a C compiler.

```sh
python -m pip install loopty
```

This installs Loopy 2025.2. Loopty also runs on Loopy's main branch, so it
installs next to a project that pins it; `loopty --version` names the Loopy
in use. See [running on Loopy main](https://github.com/xywei/loopty/blob/main/docs/loopy-main.md).

## Run it

Try the sparse matrix–vector product from a development checkout. Clone
Lanky alongside Loopty so uv can resolve the local dependency.

```sh
git clone https://github.com/xywei/lanky.git
git clone https://github.com/xywei/loopty.git
cd loopty
uv sync --group dev --python 3.13
uv run lanky check examples/spmv.py
uv run loopty run examples/spmv.py
```

Each row in this matrix can have a different number of entries. The kernel
loops over the entries that belong to row `r` and uses their column indices
to read the input vector:

```python
for r in y.dom:
    y[r] = reduce_sum(val[r, j] * x[col[r, j]] for j in val.dom[r])
```

The first command after setup explains why those accesses are valid. For
example, the declared column type `Fin[m]` places every column index inside
the length-`m` vector. The second command compiles the program and compares
its output with the native run on the example inputs. [Full kernel and worked output](https://github.com/xywei/loopty/blob/main/docs/quickstart.md)

<details>
<summary>Two excerpts from the checker</summary>

The sparse product gets its indirect-read bound from the column type.

```console
$ lanky check examples/spmv.py
...
decided  type           spmv.py:114  spmv           x[col[r, j]] is in bounds by type (col[r, j] : Fin(m))
...
```

The pair-interaction example reads a triangular array. Here isl uses the
iteration domain to check one of the reduction's subscripts.

```console
$ lanky check examples/pairs.py
...
decided  isl          pairs.py:79  pairs  f[k, p] is in bounds for every instance of e[p] = reduce_sum(...) + reduce_sum(...) (pairs.py:79)
...
```

</details>

## Explore

| If you want to… | Start here |
| --- | --- |
| Inspect a camera frame for scratches | [Write a mask and review queue](https://xywei.github.io/loopty/step-2.html) |
| Compare CPU and GPU execution with real data | [Run a spectrometer scan](https://xywei.github.io/loopty/step-4.html) |
| Estimate staffing and compare execution costs | [Warehouse orders](https://xywei.github.io/loopty/step-1.html) |
| Divide work across computers | [Plate cooling](https://xywei.github.io/loopty/step-3.html) |
| Detect a signal in a noisy recording | [Audio matching](https://xywei.github.io/loopty/step-5.html) |
| Compare GPU schedules with cuBLAS | [Separable transforms](https://xywei.github.io/loopty/step-6.html) |
| Run a verified 7 KB Wasm SIMD128 LLM in V8 / Cloudflare Workers | [WebAssembly & SIMD128](docs/wasm.md) |

The [example catalogue](https://github.com/xywei/loopty/blob/main/examples/README.md) gives commands and output for
the other kernels. For toolchains and compatibility, see [installation and
optional tools](https://github.com/xywei/loopty/blob/main/docs/setup.md) and the [Loopy compatibility notes](https://github.com/xywei/loopty/blob/main/docs/loopy-notes.md).

## Project status

One release runs on Loopy 2025.2 and on Loopy's main branch, whose domains
are namedisl sets. The 2025.2 side goes when a Loopy release on namedisl is
on PyPI. Experimental storage and scheduling capabilities have explicit
coverage and adoption conditions. [Running on Loopy main](https://github.com/xywei/loopty/blob/main/docs/loopy-main.md) · [Backend roadmap](https://github.com/xywei/loopty/issues/354) · [Changelog](https://github.com/xywei/loopty/blob/main/CHANGELOG.md)

For the earlier long-form walkthrough, architecture notes, and implementation history, see the [archived project overview](https://github.com/xywei/loopty/blob/2ef8cd661e144bc789cbd376ce09cf9598e70eaa/README.md).

## AI disclosure

This project is developed with substantial assistance from AI coding agents
(Anthropic's Claude, via Claude Code). Design, direction, and review are by
Xiaoyu Wei. Generated text and code are reviewed before release, but readers
should assume AI involvement throughout.

## Citing

To cite Loopty, use the data in [CITATION.cff](https://github.com/xywei/loopty/blob/main/CITATION.cff).
GitHub's "Cite this repository" button gives it as BibTeX or APA.

## License

[MIT](https://github.com/xywei/loopty/blob/main/LICENSE).
