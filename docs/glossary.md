# Illustrated glossary

Start with [your first computation](first.md) for a walkthrough. Use this
page to look up a term as you read an example or a compiler message.

| Question | Look up |
| --- | --- |
| What am I computing? | [Arrays and indices](#arrays-and-indices) · [Numerical work](#numerical-work) |
| How does Python become a program? | [Compilation](#compilation) · [Schedules](#schedules) |
| Who runs it, and where are the values? | [Workers](#workers) · [Memory](#memory) · [Synchronization](#synchronization) |
| How can I tell if a change worked? | [Checks and proofs](#checks-and-proofs) · [Rewriting](#rewriting) · [Measurement](#measurement) |

## Arrays and indices

Imagine a table with two rows and three columns. Indices start at zero.

```text
             column j
             0   1   2
row i = 0    8   3   9
row i = 1    6   2   7    ← row 1
                 ↑
               x[1, 1] = 2
```

| Term | Meaning |
| --- | --- |
| Scalar, vector, matrix | One number, a one-dimensional array, a two-dimensional array. A tensor can have more axes. |
| Shape, rank, extent | This array's shape is `(2, 3)`. Its rank is two, the number of axes. The extent of the column axis is three. |
| Index, subscript | `i` selects a row. The pair in `x[i, j]` selects a cell. |
| `Nat`, `Fin[n]`, `Real` | Nonnegative integers, indices from zero through `n - 1`, and real numbers. The compiled representation of a real can introduce rounding. |
| `Arr` | Loopty's typed array. `Arr[Fin[2], Fin[3], Real]` describes the table above with real entries. |
| Domain, point, iname | The domain is the set of valid index combinations. `(1, 1)` is one point. An *iname* is a loop index name such as `i`. |
| Fiber | The choices left after fixing some indices. For row 1, the column choices are 0, 1 and 2. A ragged array can have a different count per row. |
| Bound, guard | A bound limits an index. A guard such as `j <= i` filters which points execute a statement. |
| Symbolic, affine | A symbolic size `n` stands for a value supplied later. An affine expression such as `2*i + j + 1` uses fixed coefficients and a constant. Multiplying two varying indices falls outside that form. |

## Numerical work

```text
input            2     3     5
sum              └─────┴─────┘ → 10
prefix sums      2     5    10
```

| Term | Meaning |
| --- | --- |
| Reduction | Combines a set of values into one, for example `reduce_sum`. A row sum removes the column index from the output. |
| Recurrence, scan | A recurrence uses a previous result. A sum scan produces the running totals shown above. |
| Stencil | Each output uses a neighborhood of inputs. A moving average over three adjacent cells is a stencil. |
| Dense, sparse, SpMV | Dense storage reserves every entry. Sparse storage can keep only selected entries and their positions. SpMV multiplies a sparse matrix by a vector. |
| BLAS, GEMM | BLAS is a family of standard linear algebra operations. GEMM multiplies two dense matrices, with optional scaling and accumulation into an output matrix. |
| Contraction | In tensor arithmetic, summing over a shared index, as in a matrix product. Storage contraction refers to reusing memory slots. |
| Bias, ReLU | A bias is an added offset. ReLU replaces negative values with zero. Both can be applied as a final step, or *epilogue*, as each output is stored. |

## Compilation

```text
typed Python → trace → term → schedule and lower
                                    ↓
run on inputs ← build ← generated code
```

| Term | Meaning |
| --- | --- |
| Kernel, program | A `@kernel` defines work over arrays. A `@program` connects calls. One definition can lead to several [device launches](compilation.md). |
| Trace, term, IR | Tracing runs Python on symbolic arguments to record expressions and statements. A term stores this information in an intermediate representation (IR) the compiler can inspect. |
| Handle | A Python reference to part of a computation, such as `scale.i` for a loop or `scale.y` for an array. |
| Lowering | Translating a description into operations closer to what a target can execute. |
| Loopty, Loopy, Lanky | Loopty describes computations and checks transformations. Loopy supplies loop transformations and code generation. Lanky supplies mathematical types and tools for reasoning about claims. |
| Translation unit, linearization | A Loopy translation unit groups callable computations. Linearization gives an ordered sequence of loop entries, instructions, barriers and exits. |
| Target, backend, adapter | A target selects an execution environment. A backend generates or runs code for it. An adapter connects a plan to a specific implementation. |
| Launch, execution plan | A launch starts a device kernel. An [execution plan](execution.md) can also include host calls, copies and waits. |

## Schedules

A schedule describes how to perform the work. Below, a split groups five
iterations in pairs. The guard skips the last unused position.

```text
outer index      0   0   1   1   2   2
inner index      0   1   0   1   0   1
original index   0   1   2   3   4   ×

original = 2 × outer + inner
```

| Term | Meaning |
| --- | --- |
| Transform, recipe | A transform changes a schedule. A recipe combines steps into a reusable function. |
| Split, tile | Split one loop into outer and inner loops. Tile multiple axes to work on small rectangular patches. |
| Fuse, reorder, unroll | Combine loop bodies into one loop, change which loop runs inside another, or repeat a loop body explicitly in generated code. |
| Tag, binding | A tag tells the compiler how to implement an index. Binding it to a worker axis assigns iterations to workers. |
| Hoist, precompute | Move repeated work outside a loop, or calculate values early and keep them for later use. |
| Dependence | A required order between operations. A reader may need a particular write to finish first. A loop-carried dependence crosses iterations. |
| Commute, invariant | Two transforms commute for a chosen comparison if either order gives the same result under that comparison. An invariant is a property that stays true across a change. |

## Workers

```text
host submits work → device
                     ├─ group 0 → worker a, worker b
                     └─ group 1 → worker c, worker d
```

| Term | Meaning |
| --- | --- |
| HPC, CPU, GPU | High-performance computing aims to run demanding computations efficiently. A central processing unit runs general-purpose code. A graphics processing unit can run many similar operations in parallel. |
| Host, device, queue | The host submits work to a device through a queue. Ordering between operations depends on the queue and its dependencies. |
| OpenCL, CUDA | Programming systems for devices. The examples use OpenCL work items in work groups and CUDA threads in blocks. |
| Lane, warp, subgroup | A lane is one position in a group executing an instruction together. A CUDA warp has 32 lanes. A subgroup can be smaller than the full work group. |
| SIMD, SIMT, ILP | SIMD applies one instruction to multiple data elements. SIMT groups threads for execution. Instruction-level parallelism lets independent operations overlap within a worker. |
| ISA, intrinsic | An instruction set architecture defines the machine operations a processor exposes. An intrinsic is a compiler-recognized operation that can request a particular capability. |
| Collective, shuffle | A collective involves several participants. A shuffle lets a lane obtain a value from another participating lane. |
| MMA, tensor core | Multiply-accumulate on matrix fragments adds a matrix product to an accumulator. Tensor cores are hardware units that accelerate supported forms of this operation. |

## Memory

Three physical slots can hold a moving window of three live values.
Writing value 3 is safe once every reader of value 0 has finished.

```text
logical index     0   1   2   3   4   5
slot = index % 3  0   1   2   0   1   2
                  └───────────┘
                    same slot
```

| Term | Meaning |
| --- | --- |
| Value, stage, materialize | A value is what a computation produces. A storage stage describes one place to keep it. Materializing a supported plan puts those choices into a schedule. |
| Footprint, lifetime, live window | A footprint is the set of cells a computation touches. A lifetime extends through the final use. A live window holds the values still needed. |
| Placement, layout, stride | Placement chooses a slot. Layout maps that slot to an address. Stride gives the distance between successive elements along an axis. |
| Alias, allocation, view | An allocation is a block of storage. A view refers to some of it. Two accesses alias if they can touch the same location. |
| Register, register file, fragment | A register holds a value close to the arithmetic unit. A register file is a collection of registers. A fragment is a portion of a larger tile held by a worker or group. |
| DRAM, SRAM, cache, scratchpad | DRAM typically provides large device memory. SRAM often supplies smaller on-chip storage. Hardware manages a cache. Code explicitly manages a scratchpad. |
| Private, shared, global | These describe who can access storage. One worker, a group, or a wider set of workers may have access. [Local](hardware.md) has different meanings across targets. |
| Bank conflict, swizzle | A bank serves part of a memory. Concurrent requests to one bank can serialize. A swizzle permutes addresses to redistribute requests. |
| DMA, burst, prefetch | Direct memory access uses a transfer engine. A burst moves a block of data. Prefetching starts a transfer before the consumer needs the data. |

## Synchronization

```text
producer    write slot ──┐             ┌→ reuse slot
                         ↓             │
consumer                 read slot ────┘
```

| Term | Meaning |
| --- | --- |
| Agent, event, effect | In [finite plans](effects.md), an agent performs operations in order. An event names one operation. Its effects describe reads, writes and completions. |
| Producer, consumer | A producer creates a value. A consumer uses it. Their roles can change between steps. |
| Happens-before, race | Happens-before is an ordering guarantee, possibly through several steps. A race can occur when conflicting accesses lack sufficient ordering. |
| Barrier, fence, scope | A barrier lets participants rendezvous. A fence orders specified memory operations. Scope identifies the participants and storage covered by a guarantee. |
| Asynchronous, wait, release | An asynchronous operation can finish after it is issued. A wait establishes completion. A consumer releases a slot when it is safe to reuse. |
| Pipeline, double buffering | A pipeline overlaps stages of different iterations. Double buffering alternates two slots so one can be filled while the other is in use. |

## Checks and proofs

| Term | Meaning |
| --- | --- |
| Contract, obligation | A contract states requirements and guarantees. An obligation is one condition a check must establish, such as every read being in bounds. |
| Relation, map | A relation pairs inputs with outputs. A placement map can pair each logical index with its physical slot. |
| isl, Lean | isl is a library for reasoning about sets and relations of integer points. Lean is a proof assistant that checks formal proofs. See [Lean checks](lean-checks.md). |
| Decided, proved, tested, assumed | A decision procedure answered a question, a proof was checked, examples passed, or a premise was accepted. Inspect which property each label applies to. |
| Claim, undecided, waiver | A claim is generated and has no status. A decided fact is proved, refuted or undecided with a reason. A waiver accepts one undecided fact by name for one build. See [what a build rests on](compilation.md#what-a-build-rests-on). |
| Counterexample, witness | A counterexample is a concrete case violating a claim. A failure witness can name the operations and resource that expose a conflict. |
| Tolerance, roundoff | Finite precision can round arithmetic results. A tolerance states how much numerical difference a comparison accepts. |

## Rewriting

```text
a × x + b × x  ↔  (a + b) × x
two products       one product
```

| Term | Meaning |
| --- | --- |
| Rewrite, rule | Replace a matching expression using an identity under its stated assumptions. The example above uses distributivity over real numbers. |
| E-graph, e-class | An e-graph stores alternative expressions compactly. An e-class groups expressions the rules identify as equal. |
| Equality saturation, extraction | Apply rules until no new equalities appear or a budget ends. Extraction chooses an expression according to a cost estimate. |
| DAG, replay | A directed acyclic graph can store shared subexpressions once. Replay reconstructs the proposed change using supported [rewrite steps](egraphs.md). |

## Measurement

| Term | Meaning |
| --- | --- |
| Latency, throughput, bandwidth | Time to finish one operation, work completed per unit of time, and bytes transferred per unit of time. |
| FP32, FP64, FLOP/s | Floating-point formats using 32 or 64 bits. FLOP/s counts floating-point operations per second. |
| Occupancy | The fraction of a processor's supported concurrent worker groups or warps resident at once, using the target's definition. Higher occupancy alone does not guarantee shorter runtime. |
| Baseline, speedup | A baseline is the comparison run. Divide baseline time by candidate time. Going from 12 ms to 3 ms gives a 4× speedup when both measurements cover the same work. |
