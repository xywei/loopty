# Step 04 · Fuse GPU outputs

[All walkthroughs](showcases.md) · [Previous · Pack a CPU matrix](step-03.md) · [Next · Exchange fewer messages](step-05.md)


Suppose every column of a matrix product needs its own adjustment. Add
that number (the **bias**) and turn negative answers into zeros (**ReLU**,
short for rectified linear unit). These last steps are called the epilogue.

```text
One output row       42    48    54
Add column bias      +2   −80   −20
Intermediate         44   −32    34
After ReLU           44     0    34
```

## Check the answer before choosing a GPU schedule

With Loopty and NumPy installed, run `python step_04.py`. The first three
sections contain the computation, schedule and its checks. They run on a
CPU. The rest of the file implements the GPU instructions and the library
comparison. You can skip those sections on a first reading.

The tiny example uses a 2 × 4 matrix and a 4 × 3 matrix. It checks both
output rows against NumPy. From a checkout, try the same checks interactively.

```python
from examples.steps.step_04 import OPTIONS, schedule, tiny

print(tiny()[0])
plan = schedule(1024, 1024, 1024, OPTIONS["three"])
print(*plan.history, sep="\n")
for fact in plan.facts():
    print(fact.kind, fact.status.value)
```

If we save the product, then read it back to apply the epilogue, every
output makes an extra round trip through memory. **Fusion** applies the
epilogue while the running sum is still in a register. Only the final
answer is stored. Fusion can also increase the number of registers needed
at once, so we time the whole operation.

## Read the schedule by following one answer

Follow the checked schedule. Choose a cell and drag the slider back to see where it came from. Gold marks coordinates that moved or changed.

<div id="trace"></div>

Take output cell `C[133,70]` in a square product with 1,024 terms per
dot product. The first three calls to `assume` fix the dimensions. The
example allocates arrays of exactly these sizes. With `OPTIONS["three"]`,
a **block** of 128 GPU workers owns 64 rows and 64 columns. It advances
eight terms at a time. Follow term 19 in this calculation.

| Operation | What it divides | Outer coordinate | Inner coordinate |
| --- | --- | --- | --- |
| `split(linear.i, 64)` | Row 133 | Block row 2 | Row 5 |
| `split(linear.j, 64)` | Column 70 | Block column 1 | Column 6 |
| `split(linear.t, 8)` | Term 19 | Panel 2 | Term 3 |

Multiply the outer coordinate by the split size and add the inner one.
For instance, `2 × 64 + 5 = 133`. Every cell has exactly one such address.
The `interchange` puts both block coordinates first, then the two local
coordinates. This keeps a rectangle of outputs together. Because no cell
reads another output, blocks can work independently.

Loopty reports four pairs of `bijective` and `monotone` decisions for
the three splits and this change of traversal. The first checks that all
work survives exactly once. The second checks that required dependencies
still point forward. The CUDA code in section 4 implements the same tile
by hand. Section 3 checks the indexing and buffer arithmetic separately.
The GPU benchmark checks each implementation against NumPy. Those checks
allow rounding differences in tensor arithmetic.

## How much work should a block own?

In a 1,024 × 1,024 output, a 128 × 64 rectangle gives 128 teams.
A 64 × 32 rectangle gives 512 teams. That can help keep a large GPU busy.
Each team also gets fewer opportunities to reuse a value.

Here we vary the number of terms `K` in each dot product. The first
[geometry experiment](https://github.com/xywei/loopty/pull/534) kept the
64 × 32 tile fixed across three fresh seeds. The times are medians in
microseconds on one Hopper GPU, with FP64 inputs resident on the device.

| K | 128 × 64 | 64 × 32 | Fastest library path | Speedup for 64 × 32 |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 10.88 | 9.67 | 13.53 | 1.40× |
| 64 | 12.85 | 11.14 | 13.53 | 1.21× |
| 128 | 16.67 | 14.17 | 16.15 | 1.14× |
| 256 | 24.49 | 20.46 | 22.19 | 1.08× |
| 1,024 | 70.76 | 59.69 | 59.07 | 0.99× |

These wall times include host dispatch and one synchronization per batch.
For each seed the fastest library path was chosen among CuPy matrix
multiplication with one output kernel and two cuBLASLt options, fused
or with ReLU separate. The [geometry records](device-runs/geometry.csv)
also include CUDA graph replay, which reuses a recorded sequence of work.
CuPy's path could not be captured here. At `K=32` the graph result was
9.61 vs 12.50 µs. At `K=1024` it was 59.21 vs 51.20 µs.

## Overlap copying and arithmetic

Choose **Execution · Five panels** under **Follow** above. Watch a copy
hold a scratch slot until its wait. The [staging guide](staging.md)
shows how to check reuse and estimate how many blocks fit on a GPU.

A **panel** holds eight terms for every dot product in a block. To update
64 × 64 running sums, load a 64 × 8 rectangle of A and an 8 × 64 rectangle
of B. All four warps (groups of 32 threads) share these inputs. Each warp
computes a 32 × 32 quadrant using small 16 × 8 tensor operations.

A **slot** is space for one pair of panels in the block's shared memory.
In the three-stage schedule, a block starts two more copies before waiting
for the first. Look at which slot is read just before it is overwritten.

| Iteration | Start copying | Wait for and use | Slot to protect |
| ---: | --- | --- | --- |
| 0 | Panel 0 → slot 0 | — | — |
| 1 | Panel 1 → slot 1 | — | — |
| 2 | Panel 2 → slot 2 | Panel 0 | 0 |
| 3 | Panel 3 → slot 0 | Panel 1 | 1 |
| 4 | Panel 4 → slot 1 | Panel 2 | 2 |

A block barrier before arithmetic makes the completed copies visible to
all workers. Another after arithmetic stops a fast worker from overwriting
a slot while its neighbor is still reading. The `spare` variant adds a
fourth slot. Panel 3 then lands in slot 3. By the time panel 4 needs slot 0,
all workers have already passed the barrier before using panel 1. This
removes one barrier per iteration and costs 8 KiB extra shared memory per
block. Try timing the exchange on your GPU. More shared memory can reduce
how many blocks can run together.

## Does the same schedule work at 4,096?

In the [earlier pipeline experiment](gpu.md), the original tuning phase
chose `k_three_u3` at 1,024 and `k_large_u2` at 4,096. These are medians
in microseconds over three fresh seeds with CUDA graph replay.

| Side | Original selection | Three stages, unroll 3 | DGEMM + post | cuBLASLt bias + ReLU kernel | cuBLASLt fused |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,024 | 49.21 | 49.21 | 53.71 | 50.58 | 90.28 |
| 4,096 | 3,551.36 | 3,443.93 | 3,575.88 | 3,471.32 | 7,196.71 |

At 1,024 the original selection took **2.7% less time** than the fastest
library median. At 4,096 it took **2.3% more time**. The three-stage
schedule was also measured at 4,096. It beat the best library result
on two of three seeds. Comparing per-seed minima gives 3,443.93 µs
against 3,469.32 µs for the library, a difference of just 0.73%.
This is a retrospective observation. We need fresh data to check whether
it holds up. The [full records](device-runs/panels.csv) preserve the
original choices and all alternatives.

## Try the standalone implementations

The earlier results above used the original benchmark drivers. The single
file implements the same three-stage idea with different indexing code,
adds spare-slot layouts and compares more library algorithms. Here are
the results from that file on one Hopper GPU with CuPy 14.2 and CUDA 13.2.
Each row reports median microseconds over three inputs. Pick the fastest
library path separately on every input before taking its median.

<!-- timing Hopper · median across three inputs vs fastest library path -->
| Output side | Terms | Fixed choice | Example | Library | Faster on |
| ---: | ---: | --- | ---: | ---: | ---: |
| 1,024 | 32 | `small` | 9.96 | 11.72 | 3 of 3 |
| 1,024 | 1,024 | `four` | 49.90 | 49.97 | 2 of 3 |
| 4,096 | 4,096 | `wide_three` | 3,062.26 | 2,968.42 | 0 of 3 |

The thin product wins by 1.18×. A 64 × 32 block needs only two panels
of 16 terms each. Saving a trip through device memory for the output
matters more when the dot product is short. At 1,024 terms the difference
is about 0.1%, effectively a tie. At 4,096 terms the wider block
reuses data across 128 rows but needs 216 registers per thread. The
library wins by about 3%. A register count alone cannot tell us why.

The [measurements](device-runs/step04-gpu.csv) include two tuning runs
on seed 4041. We kept `four` and `wide_three` from the first of those
runs and used the earlier thin-product geometry for `small`. A broader
search favored five stages at 4,096 on that seed. That variation is one
reason to freeze the choices before measuring on fresh inputs.

Use a Hopper GPU with CuPy, CUDA 13, `nvcc`, cuBLAS and cuBLASLt. The
program prints one JSON record per shape. Start with a tuning run.

```sh
python step_04.py --gpu --sizes 1024 4096 --seed 4041 --sweep
```

Find `candidate` in each record. Lock those names in size order with
`--pick` before testing fresh inputs. The following command illustrates
the choices in the table. The `--depth` option sets the total number of
terms per output.

```sh
for seed in 4042 4043 4044; do
    python step_04.py --gpu --sizes 1024 4096 --seed "$seed" --pick four wide_three
    python step_04.py --gpu --sizes 1024 --depth 32 --seed "$seed" --pick small
done
```

Each candidate competes against a full DGEMM plus one output kernel and
the available cuBLASLt algorithms for both fused and separate ReLU.
All paths use the same inputs, output buffer and CUDA stream. Every captured
graph must match NumPy within `rtol=1e-12`, `atol=1e-10`. The timer covers
13 shuffled rounds of 16 graph replays per sample at 1,024 and three at
4,096. Compare `median_us` and inspect the raw `samples_us`. A
`speedup` greater than one favors the candidate against the fastest library
path for that input. The separate `first_bound_us` values include lazy
initialization where applicable. Some library paths have already run during
algorithm selection.
