# Compare a schedule with hardware limits

A tile might fit in a scratchpad and still demand more registers than a
block can use. A design that fits both might ask a link to deliver more
bytes per cycle than it can carry. Check each quantity at the level that
owns it.

## Describe a target

The [resource helpers](../src/loopty/stdlib/resources.py) use a name, a
unit and a scope to identify each quantity. The following example models
a hypothetical accelerator. A new device can supply different resources
and limits without changing Loopty.

```python
from loopty.stdlib.resources import Amount, Resource, compare_resources

registers = Resource("vector registers", "registers", "worker")
shared = Resource("scratchpad", "bytes", "cluster")
cache = Resource("line cache", "bytes", "cluster")
units = Resource("permutation units", "operations/cycle", "cluster")
link = Resource("mesh", "bytes/cycle", "east link")

demands = [
    Amount(registers, 24, "live vector estimate"),
    Amount(shared, 2 * 8192, "two resident tiles"),
    Amount(cache, 4096, "input working set"),
    Amount(units, 2, "two permutes each cycle"),
    Amount(link, 64, "one 64-byte packet each cycle"),
]
limits = [
    Amount(registers, 32, "example worker"),
    Amount(shared, 16384, "example cluster"),
    Amount(units, 2, "example cluster"),
    Amount(link, 32, "example network"),
]
rows = compare_resources(demands, limits)
assert [row.fits for row in rows] == [True, True, None, True, False]
```

The scratchpad is full. The cache limit is unknown. The east link would
need at least two cycles per packet. If the schedule can deliver a packet
every other cycle, compare that revised rate with the same link limit.

`fits` answers a single numerical comparison. Exceeding a storage limit
may make a launch impossible. Exceeding a rate means the proposed pace
cannot be sustained under that model. A working set smaller than the cache
can still suffer misses. [Try the cache simulator](lab.md).

Choose a common unit and scope before comparing. A per-device cache
limit cannot answer a per-cluster question. The result for a missing
match is `None`. Duplicate amounts on either side raise an error. The
adapter decides which demands overlap in time, when to sum them and
when to use the maximum. Each amount retains its source.

## Inspect compiled CUDA panels

The [panel inspector](../benchmarks/panel_assembly.py) builds six FP64
matrix product schedules with bias and ReLU. Each pair changes only
the loop unroll factor. Run the following command from a checkout with
`nvcc`, the CUDA headers and `cuobjdump` available.

```sh
python -m benchmarks.panel_assembly
```

This writes one JSON object per schedule. It compiles for SM90 and
disassembles the binaries offline. Each row records the compiler build,
target and SHA-256 hashes of the source and cubin. The `resources` entries
identify where each demand came from. The offline report leaves device
limits and `fits` unknown.

Here is one offline build with CUDA 12.9.86 for the 1024 × 1024 × 1024
problem. Compiler versions can change these results.

| Schedule | Registers per thread | Dynamic shared bytes per block | Static DMMA sites |
| --- | ---: | ---: | ---: |
| `k_small_u1` | 105 | 25,600 | 8 |
| `k_small_u8` | 120 | 25,600 | 64 |
| `k_three_u1` | 125 | 24,576 | 8 |
| `k_three_u3` | 124 | 24,576 | 24 |
| `k_large_u1` | 205 | 33,280 | 16 |
| `k_large_u2` | 208 | 33,280 | 32 |

For the small panel, unrolling raised register use while the shared
allocation stayed constant. Multiplying the first row's 105 registers by
128 threads gives a nominal demand of 13,440 registers per block. Physical
allocation can round this up. The DMMA count is the number of double
precision matrix instruction sites in the binary. A loop may execute
one site many times.

## Ask the device

With CuPy and a GPU that can load the SM90 binary, run

```sh
python -m benchmarks.panel_assembly --device
```

The inspector loads each freshly compiled cubin through
[CuPy RawModule](https://docs.cupy.dev/en/stable/reference/generated/cupy.RawModule.html)
and queries the entry point. It does not launch the kernel. The report
keeps the offline fields, adds function and device attributes and asks the
CUDA driver how many blocks of this function can reside on one streaming
multiprocessor for the chosen block size and dynamic shared allocation.

- `registers` comes from the compiler. `device.registers_per_thread`
  comes from the loaded function. The device comparison uses the latter.
- `shared_bytes` gives the dynamic launch request. The device comparison
  adds static shared memory and identifies the applicable default or
  opt-in limit.
- `device.active_blocks_per_sm` is a residency limit for this kernel in
  isolation. Measured throughput, cache hits, link utilization and actual
  concurrent execution require separate experiments.

Use the hashes to identify exactly which artifacts you compared. A CuPy
runtime compilation of the same source may produce different code.
