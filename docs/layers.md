# Where a change belongs

Start with a typed Python definition of the computation. Express a transform
as a function taking a schedule and returning a schedule. Only add a new
primitive when the existing operations cannot express the change or cannot
check its obligations.

## Find a building block

Open [the interactive table](elements.html) locally. Search by intent, such
as `reuse`, `warp` or `reorder`. Each entry gives an import, a usage
fragment, what to check and links to related operations. The table is a
documentation index. It has no runtime role in dispatch or legality.

Try [composition and named variants](composing.md) to reuse a transformation
across computations. To vary where one value lives, see the
[scoped table example](storage-plans.md). To describe which threads
participate in a device operation, see [CUDA collectives](cuda.md).

## Compose the checked steps

Use the [typed matrix product](../examples/typed_gemm.py) from the checkout.
The function below also works on other kernels with two independent output
loops. The handles belong to the supplied kernel.

```python
from loopty import Schedule
from examples.typed_gemm import matmul

def tile_outputs(s, i, j, rows, cols):
    tiled = s.tile(i, j, rows, cols)
    return tiled.tag({i.inner: "ilp", j.inner: "ilp"})

base = Schedule(matmul, target="c")
candidate = tile_outputs(base, matmul.i, matmul.j, 2, 4)
print(candidate.history)
```

The two calls record separate steps. Each can refuse an illegal transform.
The input schedule is still available for a different experiment. The
[standard recipe](../src/loopty/stdlib/transforms.py) implements this
composition with argument validation. No registration or compiler dispatch
is needed to write another one.

## Keep the dependencies one way

`src/loopty/` is organized into **9 self-documenting packages** arranged in a strict acyclic DAG (`ir` → `verify` → `backends` → `schedule` → `derive` / `pipeline` → `perf` → `migrate` / `stdlib`), enforced by `tests/test_package_boundary.py`:

```text
src/loopty/
├── __init__.py       # Minimal lazy public API (0 eager heavy imports)
├── cli.py            # CLI: check, run, calibrate, cache, skill, install-skill
├── math.py           # Elementary functions for @kernel bodies
├── plugin.py         # Lanky entry-point plugins
├── ir/               # Language, types, domains, Term IR, tracing, dim_generic, xp
├── verify/           # ISL bridge, oracle, obligations, precision, roundoff, proof/TCB gates, contracts
├── backends/         # Lowering, compiled, disk/build caches, native_c, SIMD, CUDA, OpenCL, Wasm
├── schedule/         # Schedule transforms, ring_buffer, pack, batch, guards, fusion, quantize
├── derive/           # 9-verb mathematical derivations (Waves A–F + clifford + pipeable rules)
├── pipeline/         # Multi-kernel programs, blocks, arenas, slicing, launches, out-of-core
├── perf/             # Roofline, cost model, calibration, autotile, autotune, evolve, tools/
├── migrate/          # C / Python / Julia / Loopy lifters
└── stdlib/           # Reusable standard library kernels, devices, identities, recipes
```

| Location | What belongs here |
| --- | --- |
| [IR & Verification](../src/loopty/ir), [verify](../src/loopty/verify) | Typed expressions, domains, `dim_generic` primitives, dependencies, ISL bridge, Lanky proof gates, precision bounds, and TCB domain contracts. |
| [Backends, Schedule, Derive & Pipeline](../src/loopty/schedule), [derive](../src/loopty/derive), [pipeline](../src/loopty/pipeline), [backends](../src/loopty/backends) | Checked mathematical derivations (`loopty.derive`), polyhedral & storage transforms (`Schedule`, `ring_buffer`, `quantize`), whole-pipeline arenas & slicing (`Pipeline`), and target lowering/execution (C, native C, OpenCL, CUDA, Wasm). |
| [Performance & Tools](../src/loopty/perf), [tools](../src/loopty/perf/tools) | Roofline modeling, hardware calibration, auto-tiling, evolution, benchmarking (`bench`, `compare_schedules`), autotuning (`tune`), inspection (`inspect`), parity checks (`check_against_native`), and launch tracing (`trace_launches`). Core never imports `loopty.perf.tools`. |
| [Migration](../src/loopty/migrate) | Checked C, Python, Julia, and Loopy kernel lifters. |
| [Standard library](../src/loopty/stdlib) | Reusable Python recipes, functions and claims that users import explicitly. They use only public core operations and carry their ordinary evidence. |
| [Examples](../examples) | Concrete kernels and target-specific demonstrations such as the Hopper [collective](../examples/cuda/hopper/mma.py). |
| [Benchmarks](../benchmarks) | Specialized implementations, platform calibration, proposed rewrites, ranking, timing and comparisons with vendor libraries. |
| [Agent skills](../.agents/skills) | How to plan experiments, interpret measurements and decide what to try next. |

The wheel contains the core, standard library, and tools. Use a checkout or source
distribution for the other layers. Run benchmark modules from the checkout
root. For instance, this emits CUDA without a GPU.

```sh
python -m benchmarks.profile_mma 1024 1024 1024 --tiles 2 4 --depth 8 \
    --stages 3 --swizzle AB --group 8 --unroll 3 --emit
```

Keep the dependency on Loopy unmodified. A target can implement a general
operation such as [declaring a collective](cuda.md). The example that uses it
supplies the concrete instruction, headers, layout and reference body.
Checkout-only implementations can help evaluate a proposed primitive before
it enters the core. A successful timing or numerical comparison is evidence
about a run. It does not prove that an optimization preserves semantics.

## Migration

These changes remove the old imports and methods. Do not install a separate
package named `benchmarks`. Run `python -m` from the repository root or add
that directory to `PYTHONPATH` when launching a script by path.

| Previously | Now |
| --- | --- |
| `loopty[search]` for mpmath | `loopty[precision]` for tabulation and high-precision reference values |
| `s.register_tile(i, j, rows, cols)` | `loopty.stdlib.transforms.register_tile(s, i, j, rows, cols)` |
| `loopty.math.relu` | `loopty.stdlib.activations.relu` or `where(x < 0.0, 0.0, x)` |
| `loopty.special` | `loopty.stdlib.special` |
| `loopty.known.exp_as_exp2` | `loopty.stdlib.identities.exp_as_exp2` |
| Online softmax claims in `loopty.known` | `loopty.stdlib.attention` |
| `loopty.pipeline.mainloop`, `attention` | `loopty.stdlib.pipeline` |
| `loopty.loopy_ext` and its submodules | `benchmarks.kernels` and corresponding submodules |
| `s.specialize(...)`, `s.gemms(...)` | `benchmarks.kernels.specialize(s, ...)`, `benchmarks.kernels.gemms(s, ...)` |
| `loopty.cuda.mma_bf16_64x128`, `loopty.cuda.cutlass` | [Hopper example](../examples/cuda/hopper) |
| `loopty.search.proof_gate` | `loopty.verify.proof_gate.proof_gate` |
| `loopty.search`, `platform`, `timing`, `microbench`, `egraphs`, `contractions` | Corresponding modules in `benchmarks.experiments` |
| `loopty platform`, `loopty search` | `python -m benchmarks.experiments platform`, `python -m benchmarks.experiments search` |
| `loopty.hexahedra_workgroup`, `loopty.development_window` | Corresponding modules in `benchmarks` |

## Choose where to express synchronization

Inside a kernel, use the schedule to place data and map loops onto workers.
The backend checks the [generated barriers](cooperative.md) for supported
scratchpad exchanges. Across calls, use an [execution plan](execution.md)
to name agents, resources and handoffs. The same ordering check also
applies inside a target adapter when it expands a call into a finite
[instruction stream](adapter.md).

A backend defines what an agent represents. For example, separate lanes
can share a scratchpad bank. Treating the entire group as one serial agent
would hide races between those lanes. Give concurrently advancing workers
separate identities and declare the actual participation and memory
scope of each handoff. A new instruction can use the same checks when
its effects fit this model. Its numerical semantics and the hardware
guarantees behind each edge need independent evidence.

## Follow an implementation across views

[Explore all three graphs](graphs.md) for the same exchange. A value edge
identifies a producer and a use. An execution edge encodes order or
visibility. A derivation edge represents a proposed transformation and its
checks. One coarse barrier can add many execution edges without changing
any value edge. [Transform contracts](contracts.md) let you ask which
properties of the plan survive an edit.
