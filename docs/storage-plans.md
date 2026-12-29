# Experimental storage plans

Suppose a loop needs only the last three values it produced. Once
value 0 has had its final use, value 3 can take its place. The
[slot diagram](glossary.md#memory) shows why `j % 3` works for this
pattern. Reusing slots this way is called storage contraction.

Use `contract` to give an intermediate array a smaller live window.
For more control, `Schedule.storage(value)` starts a plan for one value
at the current schedule. Each stage describes where a copy lives, who
owns it and when to fill it. You can inspect the plan before calling
`schedule.materialize(plan)` to produce a new schedule.

For the fused Burgers example in `tests/kernels/windows.py`:

```python
plan = fused.storage(burgers.f)
window = plan.stage(name="window", placement=lambda j: j % 3, registers=False)
windowed = fused.materialize(plan)
```

This uses the same legality checks, lowering, numeric behavior and history as
`fused.contract(burgers.f, lambda j: j % 3, registers=False)`. Two slots still
fail with the source read and overwrite. A failed application preserves the
source schedule. A plan must be rebuilt after changing its schedule snapshot;
this prototype does not yet transport explicit stages through transformations.

The builder also represents multiple stages and explicit consumer routing:

```python
plan = fused.storage(burgers.f)
tile = plan.stage(name="tile", uses=burgers.divergence, memory="local")
fragment = plan.stage(
    name="fragment", source=tile, uses=burgers.divergence, memory="private"
)
plan.serve(burgers.divergence, from_=fragment)
request = plan.inspect()
```

`uses` requests a footprint; `serve` explicitly selects the supplier. Stage
declaration order never selects a consumer's supplier. A source stage must
belong to the same plan. `at`, `per` and `reuse_over` accept scoped loop handles:
owner and reuse coordinates must belong to the fill context and cannot overlap.

**The generic Burgers lowering accepts one window.**
Inspection reports requested controls and a `lowering_limit`, not an inferred
footprint or a proof of legality. For a selected input read, the generic lowering
also supports a [global source and a private or OpenCL local window](movement.md). The specialized
hexahedron adapter below supports two stages on released Loopy. A single stage
can name its consumers and explicitly
serve them when their scopes cover every source read exactly once. Inspection
identifies missing or overlapping scopes. For existing temporaries, fill contexts,
reuse axes and partial consumer replacement still need a richer lowering. A part supports scoped fills as described below.
`memory="private"` requests per-work-item storage. Register placement remains
a separate option.

For example, the sole reader of the Burgers window is the divergence call:

```python
plan = fused.storage(burgers.f)
window = plan.stage(name="flux_window", uses=burgers.divergence,
                    placement=lambda j: j % 3, registers=False)
plan.serve(burgers.divergence, from_=window)
windowed = fused.materialize(plan)
```

| Example | Stage footprint and reader | Required lifetime or order |
| --- | --- | --- |
| Burgers flux | Three consecutive flux cells, read by divergence | Both neighbors must be read before a slot is overwritten. |
| L2P triangle | One box's triangular scratch, indexed by `(a,b)`, read by the box's sum | The recurrence reads the earlier row two positions back. Dropping the row coordinate loses that value. |
| Matrix product | A workgroup tile of the input feeds each work item's private fragment for the inner contraction | Tile loads finish before fragment loads. Every fragment read precedes the next overwrite of its tile slot. |
| Two time levels | A stencil writes to slot `(t+1) % 2` while reading neighbors in slot `t % 2` | All reads of the older level finish before another time step reuses it. A workgroup fence alone cannot order reads in other groups. |
| Hexahedra | The first tensor pass writes a workgroup-local intermediate for the next pass on the same element | The element must have one owner group. Every participating lane reaches a local-memory fence between the passes. |

The Burgers and L2P rows use existing single-stage lowering. The hexahedron
uses the specialized two-stage path below. The other rows
specify the ownership, reuse and synchronization that a multistage
implementation must check before it can execute those requests.

The remaining work includes inferred footprints, value versions, ownership and
coverage checks, multistage lowering, synchronization, and evidence transport
after fusion, splitting, retagging and retargeting. This is an experimental
surface for that work, not a completed richer materialization interface.

## A part: a value that lives nowhere until it is staged

A value need not be an array to have a residence. `schedule.part(where,
over=...)` names the part of a statement's value that depends only on the given
axes, computed where it is used and stored nowhere:

```python
part = schedule.part(pairs.y, over=(pairs.cls, pairs.q, pairs.s))
plan = schedule.storage(part)
plan.stage(name="G")
fast = schedule.materialize(plan)
```

This stage fills a global table once before its reader, just as
`schedule.precompute(pairs.y, over=(...), name="G")` does.
[Precompute, recompute, tabulate](precompute-search.md) describes the
evidence for the rewrite.

## Move the fill inside the consumer loop

Consider a [weighted array](../tests/test_storage_plans.py) whose statement is
`y[i, t, j] = (x[i, t] * x[i, t] + x[i, t]) * w[j]`. The part in parentheses
varies with `i` and `t` and is reused over `j`. Choose which values need to
live together by naming the outer loops where the fill should run.

```python
s = Schedule(weighted, target="c")
axes = (weighted.i, weighted.t)
part = s.part(weighted.y, over=axes)

def store_at(*loops):
    plan = s.storage(part)
    plan.stage(name="T", at=loops, memory="private")
    return s.materialize(plan)

row = store_at(weighted.i)
cell = store_at(weighted.i, weighted.t)
print(row.history)
print(row.windows["T"].extents, cell.windows["T"].extents)  # (n,) (1,)
```

Both variants keep the original mathematical definition. Materialization
composes three checked steps. For the row variant the steps are equivalent to

```python
table = s.precompute(weighted.y, over=axes, name="T")
fused = table.fuse(table.T.i, weighted.i)
row = fused.contract(fused.T, memory="private")
```

Each step appears separately in the history and retains its checks. For an
explicit window placement, name all the axes in `over`, including the outer
ones. For example, `placement=lambda i, t: t` keeps a row. At the same fill
depth, `lambda i, t: t % 2` fails the no-clobber check for general `n` because
the third cell overwrites the first before the reader reaches it.

The `at` loops must form the same ordered outer prefix of both the table axes
and the statement that reads the table. The window follows `contract`'s
`auto`, `private` or [OpenCL local](hardware.md) memory rules, including
target-specific size limits. The built-in lowering supports one destination.
Explicit owner sets, reuse axes and consumer routing for parts remain unsupported.

# Backend correspondence

Window lowering now takes an internal `WindowRequest` and returns a
`StorageResult`. The current implementation remains the default, with no new
dependency or automatic upstream-version dispatch.

For modulo windows, a separate checker reconstructs each retained instruction
from the actual input and requested placement and compares the actual output.
It checks the retained arithmetic, guards, domains, assumptions, dtype and
kernel properties. Its record binds the input, output, request and dependency
versions; replay rechecks structure, not just hashes. Corrupting an expression,
removing an instruction or changing a dtype fails even with a rebound digest.

This check is deliberately narrow. Source-level definedness licenses removal
of initialization, and no-clobber establishes lifetime legality. Register-shift
correspondence is explicitly unsupported. The window phase ends before dependency ordering. The opt-in
checks below cover the retained rewrite and one sequential execution pattern.
Code generation remains a separate obligation.

# Retained phase facts

`Schedule.storage_facts()` returns opt-in lanky facts for the retained window
rewrites. It rechecks the actual input/output objects through the
`loopty-storage` oracle, at the `decision-procedure` trust class. Existing
`Schedule.facts()` rows and their independent Lean obligations are unchanged.

```python
from lanky.ledger import Ledger

phase_facts = windowed.storage_facts(include_inputs=True)
ledger = Ledger([*burgers.facts(), *windowed.facts(), *phase_facts])
print(ledger.render())
```

The fact's scope is **the window rewrite before dependency ordering**. A
checkpoint retains its input kernel, output kernel, request and source term.
The snapshot binding detects later changes; it does not check the dependency
ordering or generated code that follows the recorded phase.

The default `storage_facts()` returns one rewrite fact per checkpoint. With
`include_inputs=True` the ledger also gets the `storage-input` facts those
rewrites depend on and their symbolic caller contracts. For the fused Burgers
three-slot modulo window, both phase checks are locally `decided` on C and
OpenCL. The chain runs from the traced assignments through the actual
pre-window instructions to their actual modulo-window replacements.

The input checker reconstructs each loop shift from its source and physical
write. For divergence, a write to `rhs[i]` corresponds to `rhs[j - 1]`, so the
candidate shift is `j = i + 1`. The checker compares the complete guarded
instance sets under the declared parameter assumptions, each read at that shift,
the grouping and literals of the value expression, and the resulting instance
map used by the lifetime obligations. It also checks the argument and temporary
declarations, physical axes and arithmetic options. Removing the dense zero-fill
rests on the original definedness fact. The source reading, preceding cast facts
and caller contract remain prerequisites. The caller contract records the
declared shape, float64 storage and buffer aliasing conditions for these symbolic
checks. Its applicability to an invocation stays `assumed`, so the full ledger
cannot report more assurance than those prerequisites supply.

This input rule covers one common dense size, scalar assignments to translated
indices, affine comparisons over sums of sizes and loop variables, and binary
float64 arithmetic on those arrays. Unknown source operations, reductions, other
storage types and transformations beyond translation by fusion need additional
rules. Their input facts carry an explicit `assumed` limit. Corrupting either
endpoint of a supported check refutes that checkpoint. Even recomputing a
locally consistent modulo output from a corrupted input leaves the complete
chain refuted. Final dependency ordering and code generation have separate
assurance requirements.

Changing schedule transformations conservatively invalidates inherited checkpoint applicability,
including changes that might ultimately be shown harmless. Attaching example
inputs preserves evidence because it does not change the symbolic kernel. Stale facts are assumed
with a stale-snapshot explanation. Retargeting rebuilds and replays the schedule,
so it captures new target-specific checkpoints. Earlier checkpoints from multiple
contractions remain historical; the newest checkpoint does not prove all earlier
phases. Register shifts remain assumed with their explicit limitation. Corrupted
retained rewrite objects refute the checkpoint-validity claim, not the program's
mathematical correctness. Unknown schemas and changed tool versions decline;
unexpected checker exceptions are
reported through lanky's existing error path. No result here is certified.

# Sequential execution order

For the fused Burgers three-slot window, `scheduled_facts()` checks the
executable Loopy kernel on C or OpenCL. The example joins the result to the
source, schedule, storage input, and symbolic caller contract in one ledger.

```python
execution, = windowed.scheduled_facts()
ledger = Ledger([
    *burgers.facts(), *windowed.facts(),
    *windowed.storage_facts(include_inputs=True), execution,
])
print(execution.status, ledger.support(execution).effective)
```

The local decision covers one launch and one sequential loop. The checker
reconstructs the writer and reader from the typed source, checks every
guarded instance through the retained input and window, and requires the
writer-to-reader dependency on the actual physical kernel. It then reads
Loopy's preprocessed and linearized program. Its launch, loop and both
instructions must execute the complete source order. The checker compares
guards, arithmetic, domains, storage ownership, tags and the callable's
inferred argument interface. A reversed sequence or missing endpoint refutes
the schedule claim even when a new identity is computed for the changed
program.

The record binds the source and storage checkpoint, physical input, final
schedule, target and checker versions. The Burgers caller contract keeps the
combined ledger conditional. Other loop nests, register shifts and hardware
mappings carry an explicit limit. Precise reduction-body endpoints, workgroup
synchronization and memory fences require further rules. Generated C and
OpenCL code are subsequent phases.

For the supported sequential window, `scheduled_facts(precise=True)` makes
a separately linearized candidate with an instance-level Loopy dependency.
The checker intersects each logical access with its instruction predicates
and parameter assumptions, then joins the writer cell map with each reader
cell map before modulo placement. It checks the resulting pairs, both
endpoint coordinates and the physical temporary name on the candidate.
For Burgers the reader at `j` needs the producers at `j` and `j-2` for
`2 <= j < n`. A pair in the same iteration executes in statement order.
The existing complete linearization check still binds the launch, guards,
ownership, and instruction order. This opt-in check covers sequential
producer-to-reader transport; device barriers and reductions remain separate
obligations.

## Backend adoption by capability

| Operation | Available today | Evidence and release condition |
| --- | --- | --- |
| Contract a sequential modulo window | Released Loopy through the current storage implementation | Structural replay checks the actual rewritten kernel. The precise Burgers check also binds both logical reads to their producers and tests their order in the linearized kernel. |
| Compare a different window placement | Opt-in development comparison | The independent observer selects the last earlier physical write and compares its logical coordinate with the source read. It accepts a rotated three-slot layout. A smaller allocation, changed access, or wrong producer fails. |
| Use upstream compute for Burgers | Development pilot with a bounded three-slot allocation | Both observed reads agreed symbolically for all legal sizes. OpenCL matched the native reference at sizes 1, 2, 3, 8 and 17. The measurements below cover one sequential kernel. Allocation bounds, value conversions and other input forms still limit adoption. |
| Lower a workgroup-local hexahedron intermediate | Specialized two-pass OpenCL pilot | Acceptance depends on the actual producer, consumer, owner, barrier participation and local fence. Numerical agreement and timing apply to the measured device and case. |
| Use a general local tile feeding a private fragment | Experimental stage descriptions | Consumer routing, per-stage ownership, lifetimes, final synchronization and rechecking after schedule changes are requirements for lowering. |

In `v0.19.0`, Loopty retired its own internal duplicate affine rewriter
(`_TransformedTermLowerer`) in favor of `loopy -> LIRTarget(lp.CTarget)`
(`loopty.backends.lir_target`), so all affine schedules and outlined
`LIRAffineRegion` blocks lower through `loopy`'s ISL AST builder with
Term/Schedule-level L3 C99 readback (`read_back`) and shared `CallPlan` runtime
contract checks.

For upstream Loopy storage/materialization and `namedisl` replacements, a default
change requires a public PyPI Loopy release beyond `2025.2` that supplies the
replacement, a supported dependency range, and passing current-release and
replacement checks for the same capability. A failed correctness check blocks that
path. An unsupported capability may use the existing implementation when its own
checks succeed. The existing `loopy 2025.2` window rewriter (`lower_window`) and
`loopty.verify.named` compatibility layer remain required until the minimum
supported public Loopy release provides their checked replacements. The `namedisl`
port retains its own release gate.

### A local plane feeding a private fragment

The hexahedron example exposes `rs_pair`, a typed program that writes a
temporary `v` with the reference-r contraction and reads it with the
reference-s contraction. Run this example from the checkout root. The
[OpenCL benchmark adapter](../benchmarks/hexahedra_workgroup.py) accepts
an explicit route for fixed sizes.

```python
from loopty import Schedule
from benchmarks.hexahedra_workgroup import materialize_rs
from examples.hexahedra import along_r, along_s, rs_pair

schedule = Schedule(rs_pair, target="opencl")
plan = schedule.storage(rs_pair.v)
use = rs_pair.along_s
tile = plan.stage(name="plane", memory="local", uses=use)
value = plan.stage(name="lane_value", source=tile, memory="private", uses=use)
plan.serve(use, from_=value)
result = materialize_rs(schedule, plan, along_r, along_s, n=3, ne=2, nq=2)
result.verify()
```

The plane's inferred footprint is `(n, n)` per workgroup `(q, e, k)`.
After a convergent local fence, lane `(j, i)` reads `plane[b, i]` into
one private binary64 scalar for reduction iteration `b`. The final
schedule must fill that scalar before the consumer reads it in the same
iteration. Inspection through `result.fact.provenance` gives both footprints,
owners, sharing, the selected consumer and all four dependency endpoints.
Explicit `at`, `per` and `reuse_over` handles must match these inferred
contexts. A changed schedule snapshot, a different logical program, an
additional writer or a conflicting consumer route is refused. The adapter
checks both source pass equations and the complete composed program before
binding evidence to the final device schedule. Other program shapes and
hardware mappings still require their own lowering.

### Three-slot Burgers comparison

Both OpenCL kernels produced the exact binary64 reference at 65,536 cells,
including the two untouched boundary values. Each trial used one CPU OpenCL
worker, one work item, a fresh process and an empty PoCL compiler cache.
The trials ran in released, candidate, candidate, released order. The build
column measures OpenCL program construction from emitted source. Device
event timestamps measure execution. Each warm value is the median of 31
launches following the first launch.

| Implementation and trial | OpenCL build (s) | First launch (ms) | Warm median (ms) |
| --- | ---: | ---: | ---: |
| Released, first | 1.582 | 0.614 | 0.547 |
| Candidate, first | 1.602 | 1.462 | 0.629 |
| Candidate, second | 1.540 | 0.968 | 0.372 |
| Released, second | 1.599 | 1.399 | 0.542 |

The candidate used an explicit constant three-slot allocation. Its warm
medians fell on either side of the released implementation's medians. These
trials measure execution after source generation and support keeping the
current default.

For an opt-in backend in a separate development environment,
`benchmarks.development_window.compare_backend_window(schedule, lower)` passes
the checked Burgers window request to `lower` on every call. The adapter
translates that request with its own pinned backend and calls
`describe_window(unit, storage_name, domain_of=...)` on the resulting typed,
linearized unit. The observer file can be loaded by path in that environment.
Its result crosses the version boundary as ordinary JSON. A backend with a
different domain representation supplies a function that reads the guarded
instruction domain from the actual kernel and its assumptions.

The observer reads the actual sequential launch, including an optional
extra producer loop bounded to one write per outer iteration. The comparator
replays the released source checks and independently selects the last write
for each physical read. It checks operand grouping and literal types,
public argument modes and layouts, stored dtype, assumptions, output address,
and both logical input coordinates. The receipt binds both kernels, the
schedule, the observation, and the checker version. Its prerequisites retain
the caller and typed-source obligations. Returned observations depend on
running the observer on the actual transformed unit. A development adapter
is an explicit trusted extraction boundary. The ordinary install and runtime
do not discover or load a development backend. The supported comparison is
a two-instruction sequential OpenCL window with contiguous one-dimensional
arrays and standard compiler options.
