# Step 04 · Fuse GPU outputs

[All walkthroughs](showcases.md) · [Previous · Pack a CPU matrix](step-03.md)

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

Run the [linear kernel](../examples/typed_gemm.py) directly in Python.

```python
import numpy as np
from examples.typed_gemm import example_inputs, linear

args = example_inputs()["linear"]
linear(**args)
product = args["A"].numpy() @ args["B"].numpy()
expected = np.maximum(product + args["b"].numpy(), 0)
np.testing.assert_allclose(args["C"].numpy(), expected)
np.testing.assert_array_equal(expected[0], [44, 0, 34])
print(expected[0])
```

If we save the product, then read it back to apply the epilogue, every
output makes an extra round trip through memory. **Fusion** applies the
epilogue while the running sum is still in a register. Only the final
answer is stored. Fusion can also increase the number of registers needed
at once, so we time the whole operation.

## How much work should a block own?

A block is a team of GPU workers assigned a rectangle of the answer.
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

## Try a different pipeline

While one set of numbers is being multiplied, another can be on its way
from memory. Inspect the [second experiment's schedules](../benchmarks/fused_gemm.py)
without launching anything.

```python
from benchmarks.fused_gemm import pipeline_pairs, specialize

problem = specialize((1024, 1024, 1024), scale=1.0, relu=True)
tile = dict(pipeline_pairs(problem))["k_three_u3"]
assert tile.block_shape == (64, 64)
```

This block covers 64 × 64 outputs. Four warps use FP64 tensor instructions
on small fragments. The schedule cycles through three buffers of depth eight
and unrolls three loop iterations together. This changes several choices at
once, so compare it with the controls in its own run.

| Square side | Selected schedule | cuBLAS DGEMM + output kernel | cuBLASLt bias + separate ReLU | cuBLASLt fused |
| ---: | ---: | ---: | ---: | ---: |
| 1,024 | 49.21 µs | 53.71 µs | 50.58 µs | 90.28 µs |
| 4,096 | 3,551.36 µs | 3,575.88 µs | 3,471.32 µs | 7,196.71 µs |

The selected schedule took **2.7% less time** at 1,024. At 4,096 the
selection was a larger tile with unroll two. It took **2.3% more time**.
A different candidate looked faster on those fresh seeds. Choosing it now
would turn the evaluation data into tuning data. See the
[per-seed results](device-runs/panels.csv).

## Repeat the experiments

Use a compatible Hopper GPU with CuPy and cuBLASLt. The runs used CuPy 14.2
and CUDA runtime 13.2. The current geometry driver explores a larger set
than the original fixed comparison. Look for `k16_rows1_tiles2x2` and
`k16_rows1`. Add `--cuda-graph` for device timing.

```sh
for seed in 231 408 583; do
    python -m benchmarks.fused_gemm 1024x1024x32 1024x1024x64 \
        1024x1024x128 1024x1024x256 1024x1024x1024 --geometry --relu --seed "$seed"
done
for seed in 1753 2111 3539; do
    python -m benchmarks.fused_gemm 1024x1024x1024 4096x4096x4096 \
        --relu --pipeline-pairs --cuda-graph --dgemm --seed "$seed"
done
```

The second command requires `libcublas.so.13`. It repeats the holdout
phase of the [pipeline comparison](gpu.md). Both tables aggregate three
seed medians from 11 shuffled rounds. The pipeline timings use CUDA events
around 16 graph replays at 1,024 and three at 4,096. Numerical checks use
NumPy with `rtol=1e-12` and `atol=1e-10`. Try comparing each schedule with
its own unroll-one control before attributing a gain to unrolling.
