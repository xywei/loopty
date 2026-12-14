# Step 09 · Follow a pulse of heat

[All walkthroughs](showcases.md) · [Previous · Collectives](step-08.md) · [Next · Weighted graph](step-10.md)

Heat the middle of a rod for an instant. Hold both ends at zero.
Where is the heat four steps later?

[Download the program](../examples/steps/step_09.py) and run
`python step_09.py` with Loopty, Lanky, NumPy and a C compiler installed.
The first example uses nine points. Only the middle point starts hot.

```text
Start    0   0   0    0      1      0    0   0   0
Step 1   0   0   0    ¼      ½      ¼    0   0   0
```

## One update

The rule for each interior point is short. Keep half its value and
add a quarter of each neighbor's value. In the Python kernel the array
`old` contains the previous temperatures. Write the new ones into
another array so the neighbors for this step stay intact.

```python
from examples.steps.step_09 import diffuse
from loopty import Schedule

one_step = Schedule(diffuse).simd(diffuse.i).with_host_isa(contract=False)
```

Each point writes a different place. The `simd` edit invites the compiler
to update several points side by side using one instruction. The last edit
targets this CPU and keeps the multiplication and addition separately
rounded. Pick point four in the diagram. Its index stays four through
both edits. The `lanes` tag changes how a processor can carry it out.

<div id="trace"></div>

## A pair of updates

Label two arrays `a` and `b`. Write a step from `a` to `b`, then
another from `b` back to `a`. The answer after each pair is in `a`.

```text
time      0       1       2       3       4
array     a ────▶ b ────▶ a ────▶ b ────▶ a
          └── first pair ─┘       second pair
```

Run the snippets together in a checkout. Each call to `prepare` checks
and **runs** its kernel. Restore the pulse afterward so that the next
calculation starts at time zero.

```python
import numpy as np
from loopty.stdlib.execution import sequence
from examples.steps.step_09 import reference

a, b = np.zeros(9), np.zeros(9)
call = one_step.compiled()
forward = call.prepare(old=a, new=b)
back = call.prepare(old=b, new=a)
advance = sequence(forward, back)

a[4] = 1.0
initial = a.copy()
advance(repeat=2)
np.testing.assert_allclose(a, reference(initial, 2))
print(a[4])  # 0.2734375
```

`sequence` builds a small C wrapper that calls both machine kernels
in order. The wrapper loops over pairs of steps. Each call to `advance`
checks both buffers once before any write. The two arrays stay alive for
the whole sequence. The return value is the last call's result mapping.

The correctness argument is induction. At the start of pair `k`, array
`a` holds the answer after `2*k` steps. The first call fills the interior
of `b` from `a`. The second fills the interior of `a` from `b`. The
endpoints remain zero. This restores the condition for pair `k+1`.
The program also checks both arrays against a separate NumPy calculation.

## When does a native loop pay?

Compare the same two compiled kernels invoked from a Python loop and
from a C loop. Both columns are medians in microseconds for 32 updates,
with 31 shuffled rounds on one AVX2 core. Inputs are reset outside
the timed interval. Both paths include their buffer checks.

<!-- timing One AVX2 core · 32 steps -->
| Points | Python loop | Native loop | Speedup |
| ---: | ---: | ---: | ---: |
| 64 | 100.090 | 7.634 | 13.11× |
| 4,096 | 228.519 | 117.589 | 1.94× |
| 65,536 | 1,941.838 | 1,762.605 | 1.10× |

At 64 points the time to dispatch each call and recheck its buffers
dominates. With longer rods the updates themselves account for more
of the time. Setup after the tiny example, including preparation and
wrapper construction, took 12.6–15.6 milliseconds. A one-off run can
spend more time setting up than computing.

Choose a free core and run the downloaded program.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset -c 0 python step_09.py --bench 64 4096 65536 --repeat 16
```

## Limits

Use directly bound [prepared host calls](preparation.md) with plain
FP64 arrays and integer sizes. A changed address, shape, stride, dtype
or permission causes a refusal before execution. Leave the arrays in
place during the call. The wrapper rejects value-dependent contracts,
heap setup, program checks and unsupported native signatures. Keep those
calls in Python so that their individual checks still run.
