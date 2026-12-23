# Memory spaces and layouts

Imagine four workers reusing a row of numbers. Each worker could keep
its own copy, or all four could share one copy. The first question is who
can read each copy. The second is when that space can be reused.
See the [three-slot illustration](glossary.md#memory).

A storage plan describes a value and its copies. For each copy, specify who owns it, how long it lives and how indices map to slots. A target adapter maps those slots to physical addresses and chooses instructions.

## What does local mean?

| Target | Per work item or thread | Shared within a group |
| --- | --- | --- |
| [OpenCL C](https://registry.khronos.org/OpenCL/specs/3.0-unified/html/OpenCL_C.html#address-space-qualifiers) | `__private` | `__local` |
| [CUDA](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#memory-hierarchy) | Registers and thread-local memory | `__shared__` within a block |

A scratchpad is storage the program manages explicitly. The word *local* alone cannot identify the owner across targets. Loopty uses `memory="local"` for an OpenCL work-group allocation. A custom target can name each pool and specify its scope separately.

A tile reused by several threads may save traffic to device memory. Extra copies, barriers, bank conflicts and reduced occupancy can also make a kernel slower. Compare against the original schedule on the same device. Check how much memory the compiled kernel actually uses.

## Allocate an OpenCL scratchpad

Consider an input used once per output along `j`. Each work item keeps its own slot in a shared array. This example demonstrates placement and ownership. There is no exchange between work items.

```python
from __future__ import annotations
from lanky.prelude import Real
from loopty import Arr, Fin, Schedule, kernel
from loopty.backends.executor import emit_code

@kernel
def scale(x: Arr[Fin[m], Fin[n], Real], w: Arr[Fin[k], Real],
          y: Arr[Fin[m], Fin[n], Fin[k], Real]):
    for i, t, j in y.dom:
        y[i, t, j] = x[i, t] * w[j]

s = Schedule(scale, target="opencl")
axes = (scale.i, scale.t)
value = s.part(scale.y.read(scale.x), over=axes)
plan = s.storage(value)
src = plan.stage(name="input", memory="global")
plan.stage(name="cache", source=src, memory="local",
           at=axes, placement=lambda i, t: t % 8)

staged = s.materialize(plan)
mapped = (staged.split(scale.t, 8)
          .on_items(scale.t.inner)
          .on_groups(scale.i))
print(emit_code(mapped))
```

The generated kernel declares `__local double cache_window[8]`. Each group owns a separate array. Within a group, mapping 16 concurrent writers onto those eight slots would overwrite live values. Loopty refuses that mapping. Try `staged.split(scale.t, 16).on_items(scale.t.inner)`.

The allocation needs constant bounds. Apply local-axis mappings after contraction. Each writer must cover the local axes. For cross-lane reads, see [cooperative scratchpad exchange](cooperative.md). A private scalar may be cheaper for this particular kernel.

## Describe another memory hierarchy

Suppose a device has one DRAM pool, a small SRAM per cluster and a register file per lane. The following adapter describes one live tile for one instance of each owner. Capacity and addresses count elements of the selected value. Continue from `s` and `value` above.

```python
from loopty.pipeline.transfers import Space, transfers

p = s.storage(value)
a = p.stage(name="input", memory=Space("dram", "device", 32))
b = p.stage(name="tile", source=a, memory=Space("sram", "cluster", 8),
            at=(scale.i,), placement=lambda i, t: t % 8)
c = p.stage(name="fragment", source=b, memory=Space("rf", "lane", 8),
            at=(scale.i,))

layouts = {
    a: lambda i, t: 16*i + t,
    b: lambda slot: slot ^ 1,
    c: lambda i, t: t % 8,
}
cells = [(1, t) for t in range(8, 16)]
moves = transfers(p, cells, layouts=layouts)
assert moves[0].writes == moves[1].reads == (1, 0, 3, 2, 5, 4, 7, 6)
```

The logical placement takes `t` modulo eight. The physical layout swaps adjacent offsets in SRAM. Change just `layouts[b]` to try another mapping. [The transfer check](../src/loopty/pipeline/transfers.py) validates capacity and rejects overlapping live addresses across the supplied stages.

## Supply an instruction mapping

The following pseudo-instructions illustrate an external emitter. An adapter can return instructions for a simulator, a compiler IR or a vendor library. The two edges may use different operations. An unrecognized edge fails the lookup.

```python
instructions = {("dram", "sram"): "copy_tile", ("sram", "rf"): "load"}

def emit(move):
    pair = move.source.memory.name, move.destination.memory.name
    return instructions[pair], move.reads, move.writes

program = [emit(move) for move in moves]
print(program)
```

The [simulator test](../tests/test_transfers.py) follows both edges and checks the final values. This finite check covers the supplied tile. [Symbolic footprints](footprints.md) can derive the input cells for a tile from its schedule. It does not derive the full footprint, establish synchronization, or prove that an instruction implements its reference. `s.materialize(p)` refuses custom spaces so the default backend cannot silently choose another allocation.

For arithmetic instructions, use [scalar implementation substitution](implementation.md) or [CUDA collectives](cuda.md) where supported. For symbolic address maps and whole-buffer properties, see [checked layouts](../examples/storage_layouts.py).

See the [simulated accelerator](adapter.md) for a complete example with two DMA buffers, explicit waits and a vector register.
