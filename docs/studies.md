# Four optimization studies

Each example starts with a specific change and checks what it preserves.
Run any Python block independently from a [development checkout](setup.md).
These examples inspect schedules and small reference inputs on the host.

| Computation | Proposed change | What to look for |
| --- | --- | --- |
| [Transpose](#transpose) | Split a row index and reorder loops | A legal change in traversal order |
| [Reduction](#reduction) | Form a tree of partial sums | A change in allowed rounding |
| [Stencil](#stencil) | Tile time and space together | A read that runs before its writer |
| [GEMM](#gemm) | Work on several output cells together | Parallel output work with the reduction order retained |

## Transpose

The [transpose](../examples/reshape_layouts.py) copies `a[i, j]` into
`b[j, i]`. With row-major arrays, incrementing `j` reads adjacent input
cells but writes output cells a whole row apart. Try processing two
input rows together so the inner loop writes pairs of adjacent cells.

```python
from examples.reshape_layouts import transpose as k
from loopty import Schedule
from loopty.schedule.order import compare_order

base = Schedule(k)
pairs = base.split(k.i, 2)
blocked = pairs.interchange(k.i.outer, k.j, k.i.inner)

assert compare_order(base, pairs).equal
difference = compare_order(base, blocked)
assert not difference.equal
print(difference.witness)
```

The split alone preserves order. The interchange can reverse a pair of
iterations. For a 2 × 2 input, compare the visits to `(0, 1)` and `(1, 0)`.

```text
original    (0, 0) → (0, 1) → (1, 0) → (1, 1)
blocked     (0, 0) → (1, 0) → (0, 1) → (1, 1)
```

Both schedules are legal because each iteration writes its own output
and reads an immutable input. The [order witness](laws.md) exhibits a
difference in strict precedence. To assess locality, vary tile dimensions
and measure effective bandwidth, including cases with incomplete tiles.
The [scratchpad harness](../benchmarks/scratchpad.py) also compares direct
and tiled GPU transposes.

## Reduction

The [sparse matrix product](../examples/spmv.py) multiplies the entries
of each row by selected vector elements and sums the products. A tree
can combine several partial sums independently. The order of additions
then matters for floating-point inputs.

```python
from examples.spmv import spmv
from loopty import Schedule
from loopty.stdlib.observations import compare_outputs

tree = Schedule(spmv).split(spmv.j, 2).realize(spmv.y, tree=True)
assert tree.reassociated == {"y"}
print(next(f.statement for f in tree.facts() if f.kind == "exactness"))

x, y, z = 1e16, -1e16, 1.0
check = compare_outputs((x + y) + z, x + (y + z), exactness="reassoc")
assert not check.equal
print(check.witness)
```

Loopty records permission to reassociate `y`. The separate scalar example
returns 1 and 0, a difference outside the `reassoc` tolerance. It illustrates
the risk of cancellation. It does not predict which tree the compiler emits
for a particular sparse row.

Compare actual outputs against a reference on short, empty, long and
cancellation-heavy rows. Inspect the [numerical policy](observations.md)
and check backend support separately. The [device report](device-runs.md)
covers the restrictions encountered when mapping variable-length rows.

## Stencil

Each interior cell at the next time step uses its two neighbors from the
current step. Keeping a small region active for several time steps might
improve reuse. The [Jacobi example](../examples/stencil_skew.py) first
tries rectangular 8 × 8 tiles, then changes the spatial coordinate.

```python
from examples.stencil_skew import rejected_tiling, skewed

refusal = rejected_tiling()
print(refusal)
print(refusal.instances)
candidate = skewed()
print(candidate.history)
```

A conflict occurs when the update at `(t=0, i=8)` writes `u[1, 8]`
and the update at `(t=1, i=7)` reads it. With space tiles starting at
0 and 8, the tile containing the reader can run first. The refusal
identifies one such pair.

Changing `i` to `i + t` turns the dependence distances `(1, -1)` and
`(1, 1)` into `(1, 0)` and `(1, 2)`. Both now move forward or stay in
place along each axis. The same rectangular tiling passes Loopty's
dependence check on the skewed coordinates. For a performance comparison,
include the cost of boundary guards and compare multiple time depths.

## GEMM

In [dense matrix multiplication](../examples/typed_gemm.py) each output
`C[i, j]` is a dot product of row `i` of `A` with column `j` of `B`.
A 2 × 4 output tile gives eight independent accumulations in a full tile.
At each reduction index the two left values and four right values can
serve all eight updates.

```python
from examples.typed_gemm import matmul, example_inputs
from loopty import Schedule
from loopty.stdlib.transforms import register_tile

candidate = register_tile(Schedule(matmul), matmul.i, matmul.j, rows=2, cols=4)
assert not candidate.reassociated
print(candidate.history)

args = example_inputs()["matmul"]
matmul(**args)
print(args["C"].numpy())
```

The recipe tiles the output loops and tags their inner indices for
instruction-level parallelism. The schedule records no reassociation
of the dot products. The Python reference computes the following array.

```text
 42   48   54
114  136  158
```

This input has three output columns, so it exercises the reference on a
shape narrower than the proposed tile. The snippet runs the original
kernel. To assess the tiled implementation, validate the generated
executable on full and partial tiles and inspect register allocation,
spills and vector instructions. Compare equal precision, layout, epilogue
and transfer boundaries. See the [specialized builders](loopy-extensions.md)
and the [held-out BLAS comparison protocol](../benchmarks/README.md#blas_comparepy).
