# Experimental storage plans

`contract` remains the convenient operation for an intermediate's live window.
`Schedule.storage(value)` builds a request scoped to a logical value and a
schedule snapshot. A stage is a residence of that value, with its own requested
memory space, fill context and owners. Constructing a plan does not change the
schedule; `schedule.materialize(plan)` returns a new schedule when supported.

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

**The multistage request above is inspectable but cannot yet be lowered.**
Inspection reports requested controls and a `lowering_limit`, not an inferred
footprint or a proof of legality. Current released loopy supports only the
single-window subset of this interface: no explicit consumer selection,
routing, fill contexts, owners, reuse axes or memory choice. Applying any of
those requests raises `UnsupportedStoragePlan`; it does not silently call
`contract` and discard the extra controls. `memory="private"` is not a promise
of register allocation. `registers` retains contraction's existing meaning.

The remaining work includes inferred footprints, value versions, ownership and
coverage checks, multistage lowering, synchronization, and evidence transport
after fusion, splitting, retagging and retargeting. This is an experimental
surface for that work, not a completed richer materialization interface.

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
correspondence is explicitly unsupported. Later dependency ordering and loopy
scheduling need separate checks. The retained result can be requested as a phase fact, described below. It is
not a certified artifact and does not complete source-to-generated-code assurance.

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
