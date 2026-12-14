# Step 01 · Exchange neighbors

[All walkthroughs](showcases.md) · [Previous · Turn a table sideways](step-00.md) · [Next · Factor a contraction](step-02.md)

Four people stand in a row. Each trades a number with the person beside them.
Does everyone have to wait for everyone else?

```text
Person       a   b      c   d
Before       8   3      9   6
              ↘ ↙        ↘ ↙
After        3   8      6   9
```

Run `python step_01.py`. Read the first four numbered sections before the
GPU code. Start with a pair number `p` and position `j` inside that pair.
In a flat array the pair begins at `2*p`. Changing its final bit with
`i ^ 1` maps `2*p` to `2*p+1` and vice versa. The map is its own inverse,
so no item gets dropped or copied twice.

## Count the required handoffs

Choose **Execution · scratchpad** under **Follow**. Advance to the first receive. Compare its prerequisites with **Execution · direct**.

<div id="trace"></div>

From a checkout, try two plans. In the first, everyone puts a number on a shared shelf
(a scratchpad) before anyone reads. In the second, each person only waits
for their partner to supply a number.

```python
from examples.steps.step_01 import direct, scratchpad, simulate
from loopty.instructions import Group

group = Group("row", ("a", "b", "c", "d"))
for exchange, edge_count in ((scratchpad, 16), (direct, 4)):
    plan = exchange(group)
    result = simulate(plan, dict(a=8, b=3, c=9, d=6))
    assert result == dict(a=3, b=8, c=6, d=9)
    assert len(plan.syncs) == edge_count
    print(exchange.name, len(plan.syncs))
```

The [simulator](../examples/execution/exchange.py) checks the plan before
copying values. You should see 16 ordering edges and then four. The first
plan connects every sender to every reader. One group barrier can implement
all 16 edges. Counting edges alone cannot predict execution time.

## Move to a GPU

Number workers from zero. Flipping the last bit with `i ^ 1` exchanges
0 with 1, 2 with 3 and so on. Every pair stays within a group of 32 workers
(a warp). We can use a register exchange called a shuffle. Since the original
numbers are already in memory, we can also just read `input[i ^ 1]`.

<!-- timing GPU exchange on SM70 · two strided copies as the library baseline -->
| FP64 values | Shared shelf, block wait | Shuffle | Indexed read | Two cuBLAS copies |
| ---: | ---: | ---: | ---: | ---: |
| 65,536 | 3.328 µs | 3.328 µs | 3.264 µs | 6.880 µs |
| 8,388,608 | 227.234 µs | 227.232 µs | 227.040 µs | 452.576 µs |

One cuBLAS call copies even positions into odd positions and a second copies
odd into even. Each single kernel took about half as long for the large
array. Changing the wait barely moved the median. This comparison only
covers two strided copies. It does not isolate the cost of a barrier.

## Repeat the experiment

The [CUDA adapter](../benchmarks/exchange.py) and
[timing harness](../benchmarks/exchange.cu) used CUDA 11.4 and an `sm_70` GPU.
Adjust the target to your device.

```sh
python step_01.py --cuda > swap.cu
nvcc -std=c++14 -O3 -arch=sm_70 swap.cu -lcublas -o swap
./swap
```

CUDA events time resident arrays over 20 rounds of 32 calls with rotating
method order. Each first call and batch is checked exactly. Compare the
[full results and generated instructions](exchange.md). If the input were a
value computed privately by each worker, which of these methods would still
work without first saving it to memory?
